"""Tests for scripts/pack_model_streaming.py zero-RAM shard-by-shard E8P packing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from dihedral_llm.quant.e8_fused import fuse_packed_transformer_projections
from dihedral_llm.quant.e8_packed import load_packed_e8_layers
from pack_model_streaming import merge_partial_manifests, pack_streaming


class _Norm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class _Attn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)


class _Mlp(nn.Module):
    def __init__(self, dim: int, ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, ff, bias=False)
        self.up_proj = nn.Linear(dim, ff, bias=False)
        self.down_proj = nn.Linear(ff, dim, bias=False)


class _Layer(nn.Module):
    def __init__(self, dim: int, ff: int) -> None:
        super().__init__()
        self.input_layernorm = _Norm(dim)
        self.self_attn = _Attn(dim)
        self.post_attention_layernorm = _Norm(dim)
        self.mlp = _Mlp(dim, ff)


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 64, ff: int = 128) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, dim)
        self.model.layers = nn.ModuleList([_Layer(dim, ff), _Layer(dim, ff)])
        self.model.norm = _Norm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)


def _write_two_shard_model(model_dir: Path) -> None:
    torch.manual_seed(7)
    m = _TinyModel()
    with torch.no_grad():
        for layer in m.model.layers:
            layer.input_layernorm.weight.copy_(torch.rand(64) * 1.5 + 0.3)
            layer.post_attention_layernorm.weight.copy_(torch.rand(64) * 1.5 + 0.3)

    sd = m.state_dict()
    shard1, shard2, weight_map = {}, {}, {}
    for k, v in sd.items():
        if k.startswith("model.layers.1.") or k == "lm_head.weight":
            shard2[k] = v
            weight_map[k] = "model-00002-of-00002.safetensors"
        else:
            shard1[k] = v
            weight_map[k] = "model-00001-of-00002.safetensors"

    model_dir.mkdir(parents=True, exist_ok=True)
    save_file(shard1, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(model_dir / "model-00002-of-00002.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 64}))


@pytest.mark.parametrize("bits", [3, 4])
def test_streaming_packer_two_shard_roundtrip(tmp_path: Path, bits: int) -> None:
    src = tmp_path / "src_model"
    out = tmp_path / "out_bundle"
    _write_two_shard_model(src)

    manifest = pack_streaming(
        model_ref=str(src),
        out_dir=str(out),
        bits=bits,
        group_size=64,
        device_str="cpu",
    )

    sub = out / f"e8p_{bits}b"
    assert (sub / "e8p_layers.safetensors").is_file()
    assert (sub / "non_linear.safetensors").is_file()
    assert (sub / "e8p_manifest.json").is_file()
    assert (out / "README.md").is_file()
    assert manifest["rmsnorm_folded"] is True
    assert manifest["n_layers"] == 14  # 2 layers * 7 linear projections (lm_head excluded)

    # Folded norms must be reset to exact 1.0 in non_linear.safetensors
    nl = load_file(str(sub / "non_linear.safetensors"))
    assert torch.allclose(nl["model.layers.0.input_layernorm.weight"], torch.ones(64))
    assert torch.allclose(nl["model.layers.1.post_attention_layernorm.weight"], torch.ones(64))
    assert "lm_head.weight" in nl

    # Reload and verify zero-copy QKV + Gate/Up fusion across shards!
    loaded, loaded_manifest = load_packed_e8_layers(str(sub), device=torch.device("cpu"))
    assert loaded_manifest["rmsnorm_folded"] is True
    fresh = _TinyModel()
    for name, mod in loaded.items():
        parts = name.split(".")
        parent = fresh
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], mod)
    fuse_stats = fuse_packed_transformer_projections(fresh)
    assert fuse_stats["n_qkv_groups_fused"] == 2.0
    assert fuse_stats["n_mlp_groups_fused"] == 2.0


def test_streaming_packer_multi_shard_output(tmp_path: Path) -> None:
    src = tmp_path / "src_model_ms"
    out = tmp_path / "out_bundle_ms"
    _write_two_shard_model(src)

    manifest = pack_streaming(
        model_ref=str(src),
        out_dir=str(out),
        bits=3,
        group_size=64,
        max_shard_mb=0.01,
        device_str="cpu",
    )

    sub = out / "e8p_3b"
    wfiles = manifest["weights_files"]
    assert isinstance(wfiles, list) and len(wfiles) >= 2
    for wf in wfiles:
        assert (sub / wf).is_file()

    loaded, loaded_manifest = load_packed_e8_layers(str(sub), device=torch.device("cpu"))
    assert loaded_manifest["n_layers"] == 14
    assert len(loaded) == 14
    fresh = _TinyModel()
    for name, mod in loaded.items():
        parts = name.split(".")
        parent = fresh
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], mod)
    fuse_stats = fuse_packed_transformer_projections(fresh)
    assert fuse_stats["n_qkv_groups_fused"] == 2.0
    assert fuse_stats["n_mlp_groups_fused"] == 2.0


def test_streaming_packer_split_layer_range_and_merge(tmp_path: Path) -> None:
    import shutil

    src = tmp_path / "src_split"
    p1 = tmp_path / "out_p1"
    p2 = tmp_path / "out_p2"
    merged_dir = tmp_path / "merged" / "e8p_3b"
    _write_two_shard_model(src)

    m1 = pack_streaming(
        model_ref=str(src),
        out_dir=str(p1),
        bits=3,
        group_size=64,
        layer_range=(0, 1),
        weights_filename="e8p_layers-part1.safetensors",
        device_str="cpu",
    )
    m2 = pack_streaming(
        model_ref=str(src),
        out_dir=str(p2),
        bits=3,
        group_size=64,
        layer_range=(1, 2),
        skip_non_linear=True,
        weights_filename="e8p_layers-part2.safetensors",
        device_str="cpu",
    )
    assert m1["n_layers"] == 7 and m1["weights_file"] == "e8p_layers-part1.safetensors"
    assert m2["n_layers"] == 7 and m2["weights_file"] == "e8p_layers-part2.safetensors"
    assert (p1 / "e8p_3b" / "non_linear.safetensors").is_file()
    assert not (p2 / "e8p_3b" / "non_linear.safetensors").exists()

    merged_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p1 / "e8p_3b" / "e8p_layers-part1.safetensors", merged_dir)
    shutil.copy2(p2 / "e8p_3b" / "e8p_layers-part2.safetensors", merged_dir)
    shutil.copy2(p1 / "e8p_3b" / "non_linear.safetensors", merged_dir)
    merged_m = merge_partial_manifests(
        [str(p1 / "e8p_3b"), str(p2 / "e8p_3b")],
        str(merged_dir / "e8p_manifest.json"),
    )
    assert merged_m["n_layers"] == 14
    assert merged_m["weights_files"] == [
        "e8p_layers-part1.safetensors",
        "e8p_layers-part2.safetensors",
    ]

    loaded, _ = load_packed_e8_layers(str(merged_dir), device=torch.device("cpu"))
    assert len(loaded) == 14
    fresh = _TinyModel()
    for name, mod in loaded.items():
        parts = name.split(".")
        parent = fresh
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], mod)
    fuse_stats = fuse_packed_transformer_projections(fresh)
    assert fuse_stats["n_qkv_groups_fused"] == 2.0
    assert fuse_stats["n_mlp_groups_fused"] == 2.0
