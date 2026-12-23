from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.geometry.ladder import verify_ladder
from dihedral_llm.models.config import DihedralConfig
from dihedral_llm.models.modeling import DihedralForCausalLM


def test_ladder_certificates():
    report = verify_ladder()
    assert report["chi_plus"] == 120
    assert report["chi_disagree_green"] == 120
    assert report["chi_disagree_shell"] == 120
    assert report["chi_disagree_product"] == 120
    assert report["crossings"] == 16
    assert report["crossings_inner"] == 8
    assert report["crossings_outer"] == 8
    assert report["same_sign_edges"] == 3720
    assert report["plus_edges"] == 1860
    assert report["minus_edges"] == 1860
    assert report["matching_adjacent"] == 120
    assert report["curvature_hinges"] == 64
    assert report["voltage_hinges"] == 56
    assert report["cycle_flips"] == 64
    assert report["cycle_kept"] == 176
    assert report["window_mass"] == 240.0
    assert report["cell600_edges"] == 720
    assert report["cell600_same"] == 644
    assert report["cell600_opposite"] == 76
    assert report["minority_count"] == 8
    assert report["majority_frame_rank"] == 10
    assert report["minority_frame_rank"] == 4
    assert abs(report["phonon_fraction"] - 0.3881966011250105) < 1e-9
    angles = report["principal_angles_deg"]
    assert abs(angles[0] - 13.28252558853896) < 1e-9


def _tiny_b() -> DihedralForCausalLM:
    cfg = DihedralConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_geometry=True,
        use_soft_quant=True,
        use_geom_attn_bias=True,
        use_clock_gate=True,
        use_parity_gate=True,
        use_graph_mp=False,
        use_fold=True,
        use_ladder=True,
        use_chi_bias=True,
        use_crossing_bias=True,
        use_same_sign_mp=True,
        use_cell600_mp=True,
        use_window_cycle=True,
        use_hinge_gate=True,
        use_phonon_split=True,
        use_clock_rope=True,
    )
    return DihedralForCausalLM(cfg)


def test_model_b_forward_backward():
    model = _tiny_b()
    x = torch.randint(0, 128, (2, 16))
    out = model(input_ids=x, labels=x)
    assert out.logits.shape == (2, 16, 128)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads, "expected gradients on Model B"


def test_model_a_defaults_leave_ladder_off():
    cfg = DihedralConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_geometry=True,
    )
    assert cfg.use_ladder is False
    model = DihedralForCausalLM(cfg)
    assert model.ladder is None
    model_b = _tiny_b()
    assert model_b.ladder is not None
    assert model_b.count_parameters() > model.count_parameters()
