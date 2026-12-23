from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.models.config import DihedralConfig
from dihedral_llm.models.modeling import DihedralForCausalLM


def _tiny(geometry: bool) -> DihedralForCausalLM:
    cfg = DihedralConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_geometry=geometry,
        use_soft_quant=geometry,
        use_geom_attn_bias=geometry,
        use_clock_gate=geometry,
        use_parity_gate=geometry,
        use_graph_mp=geometry,
        use_fold=geometry,
    )
    return DihedralForCausalLM(cfg)


def test_baseline_forward_backward():
    model = _tiny(False)
    x = torch.randint(0, 128, (2, 16))
    out = model(input_ids=x, labels=x)
    assert out.logits.shape == (2, 16, 128)
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_geometry_forward_backward():
    model = _tiny(True)
    x = torch.randint(0, 128, (2, 16))
    out = model(input_ids=x, labels=x)
    assert out.logits.shape == (2, 16, 128)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads, "expected gradients on geometry model"


def test_generate_runs():
    model = _tiny(True)
    x = torch.randint(0, 128, (1, 8))
    out = model.generate(x, max_new_tokens=3, do_sample=False)
    assert out.shape[0] == 1
    assert out.shape[1] == 11


def test_geometry_toggle_changes_module_set():
    geo = _tiny(True)
    base = _tiny(False)
    assert geo.geom is not None
    assert base.geom is None
    assert geo.count_parameters() > base.count_parameters()
