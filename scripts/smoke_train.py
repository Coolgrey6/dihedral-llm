#!/usr/bin/env python3
"""Two-step random-token smoke train. No dataset download required."""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.models.config import DihedralConfig
from dihedral_llm.models.modeling import DihedralForCausalLM


def run(kind: str) -> float:
    geometry = kind != "baseline"
    ladder = kind == "model_b"
    cfg = DihedralConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        use_geometry=geometry,
        use_graph_mp=geometry and not ladder,
        use_ladder=ladder,
        use_chi_bias=ladder,
        use_crossing_bias=ladder,
        use_same_sign_mp=ladder,
        use_cell600_mp=ladder,
        use_window_cycle=ladder,
        use_hinge_gate=ladder,
        use_phonon_split=ladder,
        use_clock_rope=ladder,
    )
    model = DihedralForCausalLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    last = None
    for _ in range(3):
        x = torch.randint(0, 256, (4, 32))
        loss = model(input_ids=x, labels=x).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
    print(kind, "smoke loss", last, "params", model.count_parameters())
    return last


if __name__ == "__main__":
    losses = [run("baseline"), run("geometry"), run("model_b")]
    if not all(torch.isfinite(torch.tensor(v)) for v in losses):
        raise SystemExit("non-finite smoke loss")
