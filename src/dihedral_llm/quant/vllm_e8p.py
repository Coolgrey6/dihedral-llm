"""vLLM Custom Quantization Plugin for Dihedral-E8 (`GPTQ-E8P`) Packed Weights.

Registers a `dihedral_e8p` quantization config and `LinearMethodBase` backend for vLLM
so pre-packed `e8p_layers.safetensors` bundles (including `rmsnorm_folded: true` Llama-3.3-70B
checkpoints) execute through our shared-memory CUDA C++ `e8p_gemv_cuda` / `e8p_dequant_t_cuda`
kernels with vLLM PagedAttention, continuous batching, and CUDA-graph capture.

Imports cleanly even when `vllm` is not installed (exposes `vllm_available()`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .e8_quant import _get_rht_matrix, _get_rht_signs
from .e8p_codec import get_e8_root_tables, get_e8p_tables
from .e8p_cuda import cuda_ext_available, e8p_dequant_t_cuda, e8p_gemv_cuda
from .e8p_triton import e8p_dequant_t_triton, e8p_gemv_triton, triton_available

try:  # pragma: no cover - optional vLLM dependency
    from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    HAS_VLLM = True
except Exception:  # pragma: no cover - runs cleanly without vLLM
    HAS_VLLM = False

    class QuantizationConfig:  # type: ignore[no-redef]
        pass

    class LinearMethodBase:  # type: ignore[no-redef]
        pass

    class LinearBase(nn.Module):  # type: ignore[no-redef]
        pass


def vllm_available() -> bool:
    return bool(HAS_VLLM)


class DihedralE8PLinearMethod(LinearMethodBase):
    """vLLM LinearMethod executing coalesced E8P packed weights via CUDA C++ / Triton."""

    def __init__(self, quant_config: "DihedralE8PConfig") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        bits = self.quant_config.bits
        group_size = self.quant_config.group_size
        out_total = sum(output_partition_sizes)
        rem = input_size_per_partition % group_size
        pad = (group_size - rem) if rem != 0 else 0
        k_pad = input_size_per_partition + pad
        k8 = k_pad // 8
        n_groups = k_pad // group_size

        primary_dtype = torch.uint16 if bits in (2, 3) else torch.int32
        layer.register_parameter(
            "packed_weight",
            nn.Parameter(torch.empty((k8, out_total), dtype=primary_dtype), requires_grad=False),
        )
        if bits == 3:
            layer.register_parameter(
                "packed_aux",
                nn.Parameter(torch.empty((k8, out_total), dtype=torch.uint8), requires_grad=False),
            )
        else:
            layer.packed_aux = None
        layer.register_parameter(
            "scales",
            nn.Parameter(torch.empty((n_groups, out_total), dtype=torch.float16), requires_grad=False),
        )
        layer.e8p_bits = bits
        layer.e8p_group_size = group_size
        layer.e8p_pad = pad
        layer.e8p_seed = self.quant_config.seed
        layer._e8p_cached_dev = None
        layer._e8p_lut = None
        layer._e8p_root_lut = None
        layer._e8p_signs = None
        layer._e8p_q = None
        layer._e8p_q_dtype = None

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        pad = int(getattr(layer, "e8p_pad", 0))
        gs = int(getattr(layer, "e8p_group_size", self.quant_config.group_size))
        bits = int(getattr(layer, "e8p_bits", self.quant_config.bits))
        seed = int(getattr(layer, "e8p_seed", self.quant_config.seed))

        xp = F.pad(x, (0, pad)) if pad else x
        dev = xp.device
        if getattr(layer, "_e8p_cached_dev", None) != dev:
            _, _, layer._e8p_lut, _ = get_e8p_tables(dev)
            _, layer._e8p_root_lut, _ = get_e8_root_tables(dev)
            layer._e8p_signs = _get_rht_signs(gs, seed, dev, torch.float32).contiguous()
            layer._e8p_cached_dev = dev
            layer._e8p_q = None

        bias_fp16 = bias.to(torch.float16).contiguous() if bias is not None else None
        m = xp.reshape(-1, xp.shape[-1]).shape[0]

        if xp.is_cuda and xp.dtype in (torch.float16, torch.bfloat16) and cuda_ext_available():
            if m <= 8 and gs == 64:
                return e8p_gemv_cuda(
                    xp,
                    layer.packed_weight,
                    layer.packed_aux,
                    layer.scales,
                    bits=bits,
                    group_size=gs,
                    bias=bias_fp16,
                    lut_packed=layer._e8p_lut,
                    root_lut_packed=layer._e8p_root_lut,
                    rht_signs=layer._e8p_signs,
                ).to(orig_dtype)

            if layer._e8p_q is None or layer._e8p_q_dtype != xp.dtype:
                layer._e8p_q, _ = _get_rht_matrix(gs, seed, dev, xp.dtype)
                layer._e8p_q_dtype = xp.dtype
            orig_s = xp.shape
            x_rot = torch.matmul(xp.reshape(*orig_s[:-1], orig_s[-1] // gs, gs), layer._e8p_q).reshape(orig_s)
            if m <= 8:
                return e8p_gemv_cuda(
                    x_rot,
                    layer.packed_weight,
                    layer.packed_aux,
                    layer.scales,
                    bits=bits,
                    group_size=gs,
                    bias=bias_fp16,
                    lut_packed=layer._e8p_lut,
                    root_lut_packed=layer._e8p_root_lut,
                    rht_signs=None,
                ).to(orig_dtype)
            w_rot_t = e8p_dequant_t_cuda(
                layer.packed_weight,
                layer.packed_aux,
                layer.scales,
                bits=bits,
                group_size=gs,
                out_dtype=x_rot.dtype,
                lut_packed=layer._e8p_lut,
                root_lut_packed=layer._e8p_root_lut,
            )
            out = torch.matmul(x_rot, w_rot_t)
            if bias is not None:
                out = out + bias.to(x_rot.dtype)
            return out.to(orig_dtype)

        # Fallback to Triton when CUDA C++ extension is unavailable
        if layer._e8p_q is None or layer._e8p_q_dtype != xp.dtype:
            layer._e8p_q, _ = _get_rht_matrix(gs, seed, dev, xp.dtype)
            layer._e8p_q_dtype = xp.dtype
        orig_s = xp.shape
        x_rot = torch.matmul(xp.reshape(*orig_s[:-1], orig_s[-1] // gs, gs), layer._e8p_q).reshape(orig_s)
        if xp.is_cuda and triton_available():
            if m == 1:
                return e8p_gemv_triton(
                    x_rot,
                    layer.packed_weight,
                    layer.packed_aux,
                    layer.scales,
                    bits=bits,
                    group_size=gs,
                    bias=bias_fp16,
                    lut_packed=layer._e8p_lut,
                    root_lut_packed=layer._e8p_root_lut,
                ).to(orig_dtype)
            w_rot_t = e8p_dequant_t_triton(
                layer.packed_weight,
                layer.packed_aux,
                layer.scales,
                bits=bits,
                group_size=gs,
                out_dtype=x_rot.dtype,
                lut_packed=layer._e8p_lut,
                root_lut_packed=layer._e8p_root_lut,
            )
            out = torch.matmul(x_rot, w_rot_t)
            if bias is not None:
                out = out + bias.to(x_rot.dtype)
            return out.to(orig_dtype)
        raise RuntimeError("DihedralE8PLinearMethod requires CUDA (e8p_cuda or Triton).")


class DihedralE8PConfig(QuantizationConfig):
    """vLLM QuantizationConfig for Dihedral-E8 2-bit / 3-bit / 4-bit E8P checkpoints."""

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 64,
        seed: int = 42,
        rmsnorm_folded: bool = True,
    ) -> None:
        super().__init__()
        if bits not in (2, 3, 4):
            raise ValueError(f"Unsupported E8P bits={bits}; expected 2, 3, or 4")
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.rmsnorm_folded = bool(rmsnorm_folded)

    def get_name(self) -> str:
        return "dihedral_e8p"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75  # Turing (T4) and newer (A100/L40S/H100/B200)

    @staticmethod
    def get_config_filenames() -> List[str]:
        return ["e8p_manifest.json", "quantize_config.json"]

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DihedralE8PConfig":
        meta = config.get("metadata", config)
        return cls(
            bits=int(meta.get("bits", 4)),
            group_size=int(meta.get("group_size", 64)),
            seed=int(meta.get("seed", 42)),
            rmsnorm_folded=bool(config.get("rmsnorm_folded", meta.get("rmsnorm_folded", True))),
        )

    def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[DihedralE8PLinearMethod]:
        if "lm_head" in prefix:
            return None
        if isinstance(layer, LinearBase) or isinstance(layer, nn.Linear):
            return DihedralE8PLinearMethod(self)
        return None


def register_vllm_dihedral_e8p() -> bool:
    """Register `dihedral_e8p` with vLLM's quantization registry if vLLM is installed."""
    if not HAS_VLLM:
        return False
    try:  # pragma: no cover - optional vLLM registration
        from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS

        QUANTIZATION_METHODS["dihedral_e8p"] = DihedralE8PConfig
        return True
    except Exception:
        return False
