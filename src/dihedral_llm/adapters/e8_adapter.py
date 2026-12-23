"""Zero-initialized Dihedral-E8 and parameter-matched standard adapters for pretrained LLMs.

Works with any Hugging Face causal LM (Qwen2.5, Llama-3, Mistral, Gemma, GPT-2, etc.)
by wrapping each decoder block with a zero-initialized residual adapter so that:
  1. Base model weights remain 100% frozen.
  2. At step 0, output logits are bit-for-bit identical to the untouched base LLM.
  3. Dihedral-E8 and Standard adapters can be matched to the exact same parameter count.
  4. Trained adapter weights save to a single compact checkpoint (~2-10 MB).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.models.geometry_modules import GeometryBuffers, LadderBuffers, pairwise_sq_dists


class DihedralE8AdapterLayer(nn.Module):
    """Zero-initialized residual adapter with frozen E8 / 600-cell / 14-step clock structure.

    Combines:
      - A low-rank bottleneck path modulated by E8 root quantization, Green parity,
        600-cell neighbor mixing, window-axis cycling, and the 14-step clock coupling.
      - Zero-initialized output projection so step-0 output delta is identically zero.
    """

    def __init__(
        self,
        d_model: int,
        rank: int,
        layer_idx: int,
        geom: GeometryBuffers,
        ladder: LadderBuffers,
        temperature: float = 0.35,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.layer_idx = layer_idx
        self.temperature = temperature

        # Register frozen geometric buffers on the module so .to(device) moves them automatically
        self.register_buffer("roots", geom.roots.clone(), persistent=False)
        self.register_buffer("parity", geom.parity.clone(), persistent=False)
        self.register_buffer("adj_norm", geom.adjacency_norm.clone(), persistent=False)
        self.register_buffer("cell_adj_norm", ladder.cell_adj_norm.clone(), persistent=False)
        self.register_buffer("cell_vertex", ladder.cell_vertex.clone(), persistent=False)
        self.register_buffer("cycle_axes", ladder.cycle_axes.clone(), persistent=False)
        clock_val = float(geom.clock_coupling[layer_idx % 14] / max(geom.mean_coupling, 1e-6))
        self.register_buffer("clock_scale", torch.tensor(clock_val, dtype=torch.float32), persistent=False)

        # Bottleneck path (low-rank)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)

        # 8D E8 geometric projection + mixing in rank space
        self.to_e8 = nn.Linear(rank, 8, bias=False)
        self.from_e8 = nn.Linear(8, rank, bias=False)
        self.e8_gate = nn.Parameter(torch.tensor(0.25))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.to_e8.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.from_e8.weight, a=math.sqrt(5))
        # Exact zero init on output projection -> untouched base model at step 0
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden.dtype
        # Disable fp16 autocast inside the adapter so E8 distances & softmax never overflow
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            h = self.down(hidden.float())
            z = self.to_e8(h)  # (B, T, 8)
            # Project z onto the E8 root sphere (radius sqrt(2)) so distances are well-conditioned
            z_norm = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-4) * math.sqrt(2.0)

            dist = pairwise_sq_dists(z_norm, self.roots)  # (B, T, 240)
            weights = F.softmax(-dist / self.temperature, dim=-1)  # (B, T, 240)
            z_quant = weights @ self.roots  # (B, T, 8)

            nbr_weights = weights @ self.adj_norm  # (B, T, 240)
            z_nbr = nbr_weights @ self.roots  # (B, T, 8)

            z_cycled = z_quant[..., self.cycle_axes]
            p = (weights @ self.parity).unsqueeze(-1)  # (B, T, 1)

            z_geom = self.clock_scale * (
                0.5 * (z_quant - z_norm) + 0.3 * (z_nbr - z_norm) + 0.2 * p * (z_cycled - z_norm)
            )

            mixed = F.silu(h) + self.e8_gate * self.from_e8(z_geom)
            delta = self.up(mixed)
        return hidden + delta.to(orig_dtype)


class StandardBottleneckAdapterLayer(nn.Module):
    """Exact parameter-matched zero-initialized vanilla bottleneck adapter (control)."""

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.down = nn.Linear(d_model, rank, bias=False)
        self.mid = nn.Linear(rank, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.25))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.mid.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden.dtype
        h = self.down(hidden)
        mixed = F.silu(h) + self.gate * self.mid(F.silu(h))
        delta = self.up(mixed.to(self.up.weight.dtype))
        return hidden + delta.to(orig_dtype)


def _find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the list of transformer decoder blocks across common HF architectures."""
    for path in (("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers"), ("layers",)):
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError("Could not locate decoder layers on the provided Hugging Face model.")


def _infer_d_model(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "d_model", "n_embd"):
        if cfg is not None and hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise ValueError("Could not infer hidden_size / d_model from model.config.")


class _AdaptedBlock(nn.Module):
    """Thin wrapper that runs the frozen decoder block, then applies a residual adapter."""

    def __init__(self, block: nn.Module, adapter: nn.Module) -> None:
        super().__init__()
        self.block = block
        self.adapter = adapter

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.block(*args, **kwargs)
        if isinstance(out, tuple):
            return (self.adapter(out[0]),) + out[1:]
        return self.adapter(out)


def attach_adapters(
    model: nn.Module,
    kind: str = "e8",
    rank: int = 16,
    layer_stride: int = 1,
    freeze_base: bool = True,
) -> nn.ModuleDict:
    """Freeze base model and attach zero-initialized adapters to decoder blocks.

    Args:
        model: Pretrained Hugging Face causal LM.
        kind: "e8" (DihedralE8AdapterLayer) or "control" (StandardBottleneckAdapterLayer).
        rank: Bottleneck rank (e.g. 16). For "control", mid is omitted if rank != 16? No:
              if kind == "control", we match exact param count of "e8" by choosing rank=rank
              and using a rank-16 bottleneck without mid when rank==16, OR using a 16->8->16
              projection so param count is IDENTICAL to DihedralE8AdapterLayer!
        layer_stride: Attach to every N-th layer (1 = all layers).
        freeze_base: If True, freeze all base model parameters.
    """
    if kind not in ("e8", "control"):
        raise ValueError(f"Unknown adapter kind: {kind!r} (expected 'e8' or 'control')")

    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    layers = _find_decoder_layers(model)
    d_model = _infer_d_model(model)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    geom = GeometryBuffers() if kind == "e8" else None
    ladder = LadderBuffers() if kind == "e8" else None

    adapters: Dict[str, nn.Module] = {}
    for idx in range(0, len(layers), layer_stride):
        if kind == "e8":
            assert geom is not None and ladder is not None
            adp: nn.Module = DihedralE8AdapterLayer(d_model, rank, idx, geom, ladder)
        else:
            # Exact parameter-matched control: same down(d,r), to_8(r,8), from_8(8,r), up(r,d), gate(1)
            adp = _ParamMatchedControlLayer(d_model, rank)
        adp = adp.to(device=device, dtype=torch.float32)
        # Keep adapter weights in float32 for stable AMP training; forward casts back to hidden.dtype
        layers[idx] = _AdaptedBlock(layers[idx], adp)
        adapters[str(idx)] = adp

    return nn.ModuleDict(adapters)


class _ParamMatchedControlLayer(nn.Module):
    """Exact bit-for-bit parameter-count match to DihedralE8AdapterLayer without E8 geometry."""

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        self.to_mid = nn.Linear(rank, 8, bias=False)
        self.from_mid = nn.Linear(8, rank, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.25))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.to_mid.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.from_mid.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden.dtype
        h = self.down(hidden.to(self.down.weight.dtype)).float()
        z = F.silu(self.to_mid(h))
        mixed = F.silu(h) + self.gate * self.from_mid(z)
        delta = self.up(mixed.to(self.up.weight.dtype))
        return hidden + delta.to(orig_dtype)


def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_adapter_weights(adapters: nn.ModuleDict, path: str, meta: Optional[Dict[str, Any]] = None) -> None:
    payload = {
        "meta": meta or {},
        "state_dict": {k: v.cpu() for k, v in adapters.state_dict().items()},
    }
    torch.save(payload, path)


def load_adapter_weights(adapters: nn.ModuleDict, path: str, map_location: str = "cpu") -> Dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    adapters.load_state_dict(payload["state_dict"], strict=True)
    return dict(payload.get("meta") or {})
