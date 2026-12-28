"""Pass 5 Pillar 1: Fused QKV & Gate+Up PackedE8Linear Engine.

Eliminates ~43% of per-token RHT transforms and Triton CUDA kernel launches on
Llama / Qwen2 / Mistral / Gemma decoders WITHOUT monkey-patching HuggingFace
attention or MLP forward methods:
  - Concatenates (q_proj, k_proj, v_proj) into ONE PackedE8Linear (e.g. 6144x4096)
    and (gate_proj, up_proj) into ONE PackedE8Linear (e.g. 28672x4096).
  - Replaces each projection with a zero-copy `_FusedSliceProxy`. On the first
    call for input tensor `x`, the shared `FusedPackedE8Group` executes ONE RHT
    and ONE SM-saturated E8P Triton launch, slices the output, and returns the
    cached slices to subsequent sibling projections before clearing references.
  - Works on both RTN-packed and Block-8 GPTQ-packed checkpoints (when sibling
    projections share an RHT seed, fusion merges their packed buffers directly
    with ZERO re-quantization and bit-exact equivalence).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .e8_packed import PackedE8Linear


class FusedPackedE8Group(nn.Module):
    """Holds one concatenated PackedE8Linear serving K sibling projections on shared input x."""

    def __init__(self, fused_linear: PackedE8Linear, split_sizes: Sequence[int]) -> None:
        super().__init__()
        self.fused_linear = fused_linear
        self.split_sizes = tuple(int(s) for s in split_sizes)
        self.num_slots = len(self.split_sizes)
        # Transient per-forward cache (cleared as soon as the final slot consumes its slice)
        self._last_x_id: int = -1
        self._last_x_shape: Optional[Tuple[int, ...]] = None
        self._cached_slices: Optional[List[Optional[torch.Tensor]]] = None
        self._remaining: int = 0

    @classmethod
    def from_packed_siblings(cls, siblings: Sequence[PackedE8Linear]) -> "FusedPackedE8Group":
        """Zero-re-quantization merge of PackedE8Linear modules sharing (in_features, bits, group_size, seed, codec)."""
        if len(siblings) < 2:
            raise ValueError("Need at least 2 sibling PackedE8Linear modules to fuse")
        ref = siblings[0]
        for s in siblings[1:]:
            if (
                s.in_features != ref.in_features
                or s.bits != ref.bits
                or s.group_size != ref.group_size
                or s.seed != ref.seed
                or s.pad != ref.pad
                or s.codec != ref.codec
            ):
                raise ValueError(
                    "Cannot zero-copy fuse sibling PackedE8Linear modules with mismatched config "
                    f"({ref.extra_repr()} vs {s.extra_repr()})"
                )
        if ref.codec != "e8p":
            raise ValueError(f"Zero-copy sibling fusion currently supports codec='e8p', got {ref.codec!r}")

        split_sizes = [s.out_features for s in siblings]
        total_out = sum(split_sizes)
        # Coalesced buffers are (K8, N) and (n_groups, N) -> concatenate along dim=1 (N)!
        packed_w = torch.cat([s.packed_weight for s in siblings], dim=1).contiguous()
        packed_aux = (
            torch.cat([s.packed_aux for s in siblings], dim=1).contiguous()
            if ref.packed_aux is not None
            else None
        )
        scales = torch.cat([s.scales for s in siblings], dim=1).contiguous()

        has_any_bias = any(s.bias is not None for s in siblings)
        if has_any_bias:
            dev = packed_w.device
            bias_dtype = next(s.bias.dtype for s in siblings if s.bias is not None)
            bias_parts = [
                s.bias.data.to(device=dev, dtype=bias_dtype)
                if s.bias is not None
                else torch.zeros((s.out_features,), device=dev, dtype=bias_dtype)
                for s in siblings
            ]
            bias = torch.cat(bias_parts, dim=0).contiguous()
        else:
            bias = None

        fused = PackedE8Linear(
            in_features=ref.in_features,
            out_features=total_out,
            packed_weight=packed_w,
            packed_aux=packed_aux,
            scales=scales,
            bits=ref.bits,
            group_size=ref.group_size,
            seed=ref.seed,
            pad=ref.pad,
            bias=bias,
            codec="e8p",
        )
        return cls(fused, split_sizes)

    def clear_cache(self) -> None:
        self._last_x_id = -1
        self._last_x_shape = None
        self._cached_slices = None
        self._remaining = 0

    def forward_slot(self, slot_idx: int, x: torch.Tensor) -> torch.Tensor:
        x_id = id(x)
        x_shape = tuple(x.shape)
        if (
            self._cached_slices is not None
            and self._last_x_id == x_id
            and self._last_x_shape == x_shape
            and self._cached_slices[slot_idx] is not None
        ):
            out = self._cached_slices[slot_idx]
            assert out is not None
            self._cached_slices[slot_idx] = None
            self._remaining -= 1
            if self._remaining <= 0:
                self.clear_cache()
            return out

        # First sibling call for this input tensor: execute ONE fused RHT + ONE fused Triton kernel
        y_all = self.fused_linear(x)
        slices = list(torch.split(y_all, self.split_sizes, dim=-1))
        out = slices[slot_idx]
        slices[slot_idx] = None
        self._last_x_id = x_id
        self._last_x_shape = x_shape
        self._cached_slices = slices
        self._remaining = self.num_slots - 1
        return out


class _FusedSliceProxy(nn.Module):
    """Drop-in replacement for q_proj/k_proj/v_proj or gate_proj/up_proj backed by FusedPackedE8Group.

    Only slot 0 registers the `FusedPackedE8Group` as a real PyTorch submodule so that
    `model.parameters()`, `model.buffers()`, `.to(device)`, and VRAM accounting count
    the fused weight buffer exactly ONCE (zero duplicate tensors or parameter counting).
    """

    def __init__(self, group: FusedPackedE8Group, slot_idx: int) -> None:
        super().__init__()
        self.slot_idx = int(slot_idx)
        self.in_features = group.fused_linear.in_features
        self.out_features = group.split_sizes[slot_idx]
        if slot_idx == 0:
            self._owned_group = group
        else:
            # Store non-owning reference outside _modules so state_dict / .to() never double-counts
            object.__setattr__(self, "_shared_group", group)

    @property
    def group(self) -> FusedPackedE8Group:
        if self.slot_idx == 0:
            return self._owned_group
        return object.__getattribute__(self, "_shared_group")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.group.forward_slot(self.slot_idx, x)

    def extra_repr(self) -> str:
        return (
            f"slot={self.slot_idx}/{self.group.num_slots}, "
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"fused_out={self.group.fused_linear.out_features}"
        )


def _iter_decoder_layers(model: nn.Module) -> Sequence[nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    return ()


def fuse_packed_transformer_projections(model: nn.Module) -> Dict[str, float]:
    """Fuse sibling (q_proj, k_proj, v_proj) and (gate_proj, up_proj) PackedE8Linear layers in-place.

    Sibling projections must share the same (bits, group_size, seed, codec='e8p').
    Returns fusion statistics including launch reduction percentage.
    """
    layers = _iter_decoder_layers(model)
    n_qkv_fused = 0
    n_mlp_fused = 0
    orig_linears = sum(1 for m in model.modules() if isinstance(m, PackedE8Linear))

    for layer in layers:
        # Fuse self_attn (q_proj, k_proj, v_proj)
        attn = getattr(layer, "self_attn", None)
        if attn is not None and all(
            isinstance(getattr(attn, name, None), PackedE8Linear)
            for name in ("q_proj", "k_proj", "v_proj")
        ):
            sibs = (attn.q_proj, attn.k_proj, attn.v_proj)
            if len({(s.bits, s.group_size, s.seed, s.pad, s.codec) for s in sibs}) == 1 and sibs[0].codec == "e8p":
                grp = FusedPackedE8Group.from_packed_siblings(sibs)
                attn.q_proj = _FusedSliceProxy(grp, 0)
                attn.k_proj = _FusedSliceProxy(grp, 1)
                attn.v_proj = _FusedSliceProxy(grp, 2)
                n_qkv_fused += 1

        # Fuse mlp (gate_proj, up_proj) — dense or MoE experts/shared_expert
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            def _try_fuse_gate_up(mod: Optional[nn.Module]) -> bool:
                if mod is None:
                    return False
                if all(isinstance(getattr(mod, name, None), PackedE8Linear) for name in ("gate_proj", "up_proj")):
                    sibs = (mod.gate_proj, mod.up_proj)
                    if len({(s.bits, s.group_size, s.seed, s.pad, s.codec) for s in sibs}) == 1 and sibs[0].codec == "e8p":
                        grp = FusedPackedE8Group.from_packed_siblings(sibs)
                        mod.gate_proj = _FusedSliceProxy(grp, 0)
                        mod.up_proj = _FusedSliceProxy(grp, 1)
                        return True
                return False

            if _try_fuse_gate_up(mlp):
                n_mlp_fused += 1

            experts = getattr(mlp, "experts", None)
            if isinstance(experts, (nn.ModuleList, nn.ModuleDict)):
                exp_iter = experts.values() if isinstance(experts, nn.ModuleDict) else experts
                for exp in exp_iter:
                    if _try_fuse_gate_up(exp):
                        n_mlp_fused += 1

            for shared_attr in ("shared_expert", "shared_experts"):
                if _try_fuse_gate_up(getattr(mlp, shared_attr, None)):
                    n_mlp_fused += 1

    fused_linears = sum(1 for m in model.modules() if isinstance(m, PackedE8Linear))
    reduction_pct = (1.0 - fused_linears / max(orig_linears, 1)) * 100.0 if orig_linears else 0.0
    return {
        "n_qkv_groups_fused": float(n_qkv_fused),
        "n_mlp_groups_fused": float(n_mlp_fused),
        "orig_packed_linears": float(orig_linears),
        "fused_packed_linears": float(fused_linears),
        "launch_reduction_pct": round(reduction_pct, 2),
    }
