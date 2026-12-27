"""Lazy JIT loader & dispatcher for shared-memory LUT CUDA C++ E8P kernels.

Automatically compiles `csrc/e8p_cuda.cu` on first CUDA call (cached in torch's extension
build directory) and falls back cleanly to Triton/PyTorch when nvcc or CUDA is absent, or
when `DIHEDRAL_DISABLE_CUDA_EXT=1` is set in the environment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .e8p_codec import get_e8_root_tables, get_e8p_tables

_EXT_MODULE: Any = None
_EXT_TRIED: bool = False
_EXT_ERROR: Optional[str] = None
_SM_CACHE: Dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    idx = int(device.index or 0)
    sm = _SM_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_CACHE[idx] = sm
    return sm


def _load_extension() -> Any:
    global _EXT_MODULE, _EXT_TRIED, _EXT_ERROR
    if _EXT_TRIED:
        return _EXT_MODULE
    _EXT_TRIED = True
    if os.environ.get("DIHEDRAL_DISABLE_CUDA_EXT", "").strip() in ("1", "true", "TRUE", "yes"):
        _EXT_ERROR = "Disabled via DIHEDRAL_DISABLE_CUDA_EXT"
        return None
    if not torch.cuda.is_available():
        _EXT_ERROR = "CUDA unavailable"
        return None

    cu_path = Path(__file__).resolve().parent / "csrc" / "e8p_cuda.cu"
    if not cu_path.is_file():
        _EXT_ERROR = f"Missing CUDA source: {cu_path}"
        return None

    try:
        from torch.utils.cpp_extension import load

        _EXT_MODULE = load(
            name="dihedral_e8p_cuda_v3",
            sources=[str(cu_path)],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-lineinfo",
                "--expt-relaxed-constexpr",
            ],
            verbose=False,
        )
        return _EXT_MODULE
    except Exception as exc:  # pragma: no cover - fallback when nvcc/ninja missing
        _EXT_ERROR = str(exc)
        _EXT_MODULE = None
        return None


def cuda_ext_available() -> bool:
    """Return True if the compiled CUDA C++ E8P extension is ready on this machine."""
    if os.environ.get("DIHEDRAL_DISABLE_CUDA_EXT", "").strip() in ("1", "true", "TRUE", "yes"):
        return False
    if not torch.cuda.is_available():
        return False
    return _load_extension() is not None


def cuda_ext_error() -> Optional[str]:
    return _EXT_ERROR


def _choose_split_k(m: int, n: int, k: int, n_groups: int, sm_count: int) -> int:
    """Choose Split-K tuned for BLOCK_N=256 DP4A kernel (~1000-3500 blocks on A100/H100)."""
    grid_n = (n + 255) // 256
    m_tile = 1 if m == 1 else (4 if m <= 4 else 8)
    grid_m = (m + m_tile - 1) // m_tile
    base_blocks = grid_n * grid_m
    if sm_count >= 80:
        # Empirically optimal on A100-SXM4 (108 SMs): ~8-16 groups/block keeps L2 hot
        if m == 1:
            if k >= 16384:
                sk = 64
            elif n >= 32768:
                sk = 16
            else:
                sk = 32
        else:
            # Cap partial buffer size for batched M=4..8 while saturating SMs
            sk = 16 if k >= 16384 else (8 if n < 32768 else 4)
        return max(1, min(sk, n_groups))
    target_blocks = max(128, 6 * sm_count)
    if base_blocks >= target_blocks:
        return 1
    sk = (target_blocks + base_blocks - 1) // base_blocks
    return max(1, min(sk, 16, n_groups))


def e8p_gemv_cuda(
    x: torch.Tensor,
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
    lut_packed: Optional[torch.Tensor] = None,
    root_lut_packed: Optional[torch.Tensor] = None,
    rht_signs: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
) -> torch.Tensor:
    """Run shared-memory LUT CUDA C++ E8P GEMV/batched decode (M=1..8) with optional fused RHT."""
    ext = _load_extension()
    if ext is None:
        raise RuntimeError(f"CUDA C++ E8P extension unavailable: {_EXT_ERROR}")

    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.contiguous().reshape(-1, k)
    m = x_2d.shape[0]
    n_groups = int(scales_t.shape[0])
    n = int(scales_t.shape[1])

    if lut_packed is None:
        _, _, lut_packed, _ = get_e8p_tables(x.device)
    if root_lut_packed is None:
        _, root_lut_packed, _ = get_e8_root_tables(x.device)

    sk = (
        int(split_k)
        if split_k is not None
        else _choose_split_k(m, n, k, n_groups, _sm_count(x.device))
    )
    out_2d = ext.e8p_gemv_cuda(
        x_2d,
        primary_t,
        aux_t,
        scales_t,
        bias,
        lut_packed,
        root_lut_packed,
        rht_signs,
        int(bits),
        int(group_size),
        int(sk),
    )
    return out_2d.reshape(*orig_shape[:-1], n)


def e8p_dequant_t_cuda(
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype = torch.float16,
    lut_packed: Optional[torch.Tensor] = None,
    root_lut_packed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Materialize transposed W_rot^T (K, N) via shared-memory LUT CUDA C++ kernel."""
    ext = _load_extension()
    if ext is None:
        raise RuntimeError(f"CUDA C++ E8P extension unavailable: {_EXT_ERROR}")

    if lut_packed is None:
        _, _, lut_packed, _ = get_e8p_tables(primary_t.device)
    if root_lut_packed is None:
        _, root_lut_packed, _ = get_e8_root_tables(primary_t.device)

    out_bf16 = out_dtype == torch.bfloat16
    return ext.e8p_dequant_t_cuda(
        primary_t,
        aux_t,
        scales_t,
        lut_packed,
        root_lut_packed,
        int(bits),
        int(group_size),
        bool(out_bf16),
    )
