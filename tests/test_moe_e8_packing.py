"""Unit tests for MoE RMSNorm folding, E8P packing, router exclusion, and expert fusion."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.quant.e8_fused import fuse_packed_transformer_projections
from dihedral_llm.quant.e8_packed import (
    PackedE8Linear,
    fold_rmsnorm_into_linears,
    load_packed_e8_layers,
    pack_model_linear_weights,
    save_packed_e8_layers,
)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class _SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MoEBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([_SwiGLUExpert(d_model, d_ff) for _ in range(n_experts)])
        self.shared_expert = _SwiGLUExpert(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_logits = self.gate(x)
        probs = torch.softmax(router_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True)
        out = self.shared_expert(x)
        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx
            weight = (topk_vals * mask.to(topk_vals.dtype)).sum(dim=-1, keepdim=True)
            out = out + expert(x) * weight
        return out


class _SelfAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # Simple non-causal attention for shape/exactness smoke test
        scores = torch.matmul(q, k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class _DecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_experts: int = 4) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(d_model)
        self.self_attn = _SelfAttn(d_model)
        self.post_attention_layernorm = _RMSNorm(d_model)
        self.mlp = _MoEBlock(d_model, d_ff, n_experts=n_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _SyntheticMoECausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64, d_ff: int = 128, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_DecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.model.norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

        # Inject non-unit RMSNorm scales to test exact gauge folding
        with torch.no_grad():
            for layer in self.model.layers:
                layer.input_layernorm.weight.copy_(torch.rand(d_model) * 1.8 + 0.2)
                layer.post_attention_layernorm.weight.copy_(torch.rand(d_model) * 1.8 + 0.2)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        x = self.model.norm(x)
        return SimpleNamespace(logits=self.lm_head(x))


def test_moe_rmsnorm_folding_exact() -> None:
    torch.manual_seed(0)
    model = _SyntheticMoECausalLM().eval()
    ref_model = copy.deepcopy(model)
    ids = torch.randint(0, 128, (1, 12))

    with torch.no_grad():
        ref_logits = ref_model(ids).logits
        folded = fold_rmsnorm_into_linears(model)
        new_logits = model(ids).logits

    assert len(folded) == 4  # 2 layers * (input_layernorm + post_attention_layernorm)
    max_diff = (ref_logits - new_logits).abs().max().item()
    assert max_diff < 1e-4, f"Expected exact MoE RMSNorm folding (<1e-4), got {max_diff}"


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_moe_pack_excludes_router_and_fuses_experts(bits: int) -> None:
    torch.manual_seed(1)
    model = _SyntheticMoECausalLM(d_model=64, d_ff=128, n_layers=2).eval()
    ids = torch.randint(0, 128, (1, 8))

    stats = pack_model_linear_weights(
        model,
        bits=bits,
        group_size=64,
        codec="e8p",
        fuse_projections=True,
    )

    # Router and lm_head must stay unquantized nn.Linear!
    assert isinstance(model.lm_head, nn.Linear)
    for layer in model.model.layers:
        assert isinstance(layer.mlp.gate, nn.Linear)
        # Experts and shared expert down_proj must be PackedE8Linear
        for exp in layer.mlp.experts:
            assert isinstance(exp.down_proj, PackedE8Linear)
        assert isinstance(layer.mlp.shared_expert.down_proj, PackedE8Linear)

    assert stats["n_qkv_groups_fused"] == 2.0
    # 2 layers * (4 experts + 1 shared_expert) = 10 fused gate+up groups
    assert stats["n_mlp_groups_fused"] == 10.0
    assert stats["compression_ratio"] > 3.5

    with torch.no_grad():
        out = model(ids).logits
    assert torch.isfinite(out).all()


def test_moe_save_and_load_roundtrip(tmp_path) -> None:
    torch.manual_seed(2)
    model = _SyntheticMoECausalLM(d_model=64, d_ff=128, n_layers=1).eval()
    fresh = copy.deepcopy(model)
    ids = torch.randint(0, 128, (1, 6))

    pack_model_linear_weights(model, bits=3, group_size=64, codec="e8p", fuse_projections=False)
    save_dir = tmp_path / "moe_e8p_3b"
    manifest = save_packed_e8_layers(model, str(save_dir), metadata={"bits": 3, "group_size": 64})
    assert manifest["n_layers"] > 0

    loaded, loaded_manifest = load_packed_e8_layers(str(save_dir), device=torch.device("cpu"))
    assert loaded_manifest["rmsnorm_folded"] is True
    assert "model.layers.0.mlp.gate" not in loaded
    assert "model.layers.0.mlp.experts.0.gate_proj" in loaded

    # Replace into fresh model and verify fusion + finite forward pass
    for name, mod in loaded.items():
        parts = name.split(".")
        parent = fresh
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], mod)
    if loaded.folded_norms:
        with torch.no_grad():
            for npath in loaded.folded_norms:
                parts = npath.split(".")
                node = fresh
                for p in parts:
                    node = getattr(node, p)
                node.weight.data.fill_(1.0)
    fuse_stats = fuse_packed_transformer_projections(fresh)
    assert fuse_stats["n_mlp_groups_fused"] == 5.0
    with torch.no_grad():
        assert torch.isfinite(fresh(ids).logits).all()
