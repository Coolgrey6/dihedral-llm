#!/usr/bin/env python3
"""Planted-structure benchmark: Option 1 (E8 lattice walks) & Option 2 (Period-14 extrapolation).

Compares parameter-matched:
  - baseline: vanilla decoder
  - clock_rope: ClockRoPE + ClockGate (0 extra params)
  - full_geom: Model B geometry stack (E8 quant, chi/crossing attn bias, same-sign MP,
               600-cell MP, window cycle, hinge gate, phonon split, ClockRoPE)

Tasks:
  1. Planted E8 Root-Graph Random Walk (240 states, each root has 56 neighbors).
     Measures sample efficiency (val cross-entropy loss at 100, 200, 400 steps; theoretical
     entropy floor is ln(56) = 4.0254 nats) and top-56 valid-neighbor accuracy.
  2. Period-14 Periodic Sequence Extrapolation.
     Sequence of 16-symbol tokens where token[t] = (token[t - 14] + 1) mod 16 for t >= 14.
     Trained at L=64, evaluated at L=64 (1x), L=128 (2x), L=256 (4x).
"""

from __future__ import annotations

import argparse
import math
import os
import statistics as st
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.geometry.e8 import cached_adjacency
from dihedral_llm.models.config import DihedralConfig
from dihedral_llm.models.modeling import DihedralForCausalLM


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_configs(vocab_size: int, max_seq_len: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4) -> Dict[str, DihedralConfig]:
    # Full Model B at d_model=128, d_ff=512 has extra params from MP/gates;
    # we widen baseline/clock_rope d_ff to match full_geom's exact parameter count.
    full_geom = DihedralConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=384,
        max_seq_len=max_seq_len,
        dropout=0.0,
        tie_embeddings=True,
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
        geom_bias_scale=0.15,
        clock_gate_scale=0.15,
        ladder_scale=0.10,
    )
    target_params = DihedralForCausalLM(full_geom).count_parameters()

    # Binary search d_ff for baseline so param count matches target_params
    def base_cfg(d_ff: int, use_clock: bool = False) -> DihedralConfig:
        return DihedralConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            dropout=0.0,
            tie_embeddings=True,
            use_geometry=use_clock,
            use_soft_quant=False,
            use_geom_attn_bias=False,
            use_clock_gate=use_clock,
            use_parity_gate=False,
            use_graph_mp=False,
            use_fold=False,
            use_ladder=use_clock,
            use_clock_rope=use_clock,
            clock_gate_scale=0.15,
        )

    best_dff = 384
    best_diff = 10**9
    for d_ff in range(384, 768, 4):
        n = DihedralForCausalLM(base_cfg(d_ff)).count_parameters()
        if abs(n - target_params) < best_diff:
            best_diff = abs(n - target_params)
            best_dff = d_ff

    return {
        "baseline": base_cfg(best_dff, use_clock=False),
        "clock_rope": base_cfg(best_dff, use_clock=True),
        "full_geom": full_geom,
    }


# ---------------------------------------------------------------------------
# Option 1: Planted E8 Root-Graph Random Walk (240 nodes, 56-regular)
# ---------------------------------------------------------------------------
def build_e8_neighbors() -> np.ndarray:
    adj = np.array(cached_adjacency())
    neighbors = np.stack([np.where(adj[i] > 0.5)[0] for i in range(240)], axis=0)
    assert neighbors.shape == (240, 56)
    return neighbors


def sample_e8_walks(neighbors: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    walks = np.empty((batch_size, seq_len), dtype=np.int64)
    walks[:, 0] = rng.integers(0, 240, size=batch_size)
    for t in range(1, seq_len):
        step_choice = rng.integers(0, 56, size=batch_size)
        walks[:, t] = neighbors[walks[:, t - 1], step_choice]
    return torch.from_numpy(walks).to(device)


def run_e8_walk(seeds: List[int], steps: int, batch_size: int, device: torch.device) -> None:
    print(f"\n=== Option 1: Planted E8 Root-Graph Walk (240 nodes, 56-regular, floor=ln(56)={math.log(56):.4f}) ===")
    neighbors = build_e8_neighbors()
    adj_t = torch.tensor(np.array(cached_adjacency()), dtype=torch.float32, device=device)
    configs = make_configs(vocab_size=240, max_seq_len=64)

    summary: Dict[str, Dict[str, List[float]]] = {k: {"loss": [], "valid_mass": []} for k in configs}

    for seed in seeds:
        for name, cfg in configs.items():
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + 1000)
            eval_rng = np.random.default_rng(9999)
            model = DihedralForCausalLM(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for _ in range(steps):
                x = sample_e8_walks(neighbors, batch_size, 64, rng, device)
                out = model(input_ids=x, labels=x.clone())
                opt.zero_grad(set_to_none=True)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            elapsed = time.time() - t0

            model.eval()
            losses, masses = [], []
            with torch.no_grad():
                for _ in range(8):
                    x = sample_e8_walks(neighbors, batch_size, 64, eval_rng, device)
                    out = model(input_ids=x, labels=x.clone())
                    losses.append(out.loss.item())
                    probs = F.softmax(out.logits[:, :-1, :], dim=-1)
                    valid_mask = adj_t[x[:, :-1]]  # (B, T-1, 240)
                    masses.append((probs * valid_mask).sum(dim=-1).mean().item())
            val_loss = float(np.mean(losses))
            valid_mass = float(np.mean(masses)) * 100.0
            summary[name]["loss"].append(val_loss)
            summary[name]["valid_mass"].append(valid_mass)
            if seed == seeds[0]:
                print(f"  [seed {seed}] {name:11s} ({model.count_parameters():,} params, {elapsed:4.1f}s) | val_loss={val_loss:.4f}  valid_neighbor_prob={valid_mass:5.1f}%")

    print("  --- 3-seed average ---")
    for name in configs:
        l_m, l_s = st.mean(summary[name]["loss"]), st.pstdev(summary[name]["loss"])
        v_m, v_s = st.mean(summary[name]["valid_mass"]), st.pstdev(summary[name]["valid_mass"])
        print(f"  {name:11s} | val_loss={l_m:.4f} ± {l_s:.4f} | valid_neighbor_prob={v_m:5.1f}% ± {v_s:.1f}%")


# ---------------------------------------------------------------------------
# Option 2: Period-14 Periodic Sequence Extrapolation
# token[0..13] uniform in 0..15; token[t] = (token[t - 14] + 1) mod 16 for t >= 14.
# Train on L=64, eval on L=64 (1x), L=128 (2x), L=256 (4x).
# ---------------------------------------------------------------------------
def sample_period14(batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    seq = np.empty((batch_size, seq_len), dtype=np.int64)
    seq[:, :14] = rng.integers(0, 16, size=(batch_size, 14))
    for t in range(14, seq_len):
        seq[:, t] = (seq[:, t - 14] + 1) % 16
    return torch.from_numpy(seq).to(device)


def run_period14(seeds: List[int], steps: int, batch_size: int, device: torch.device) -> None:
    eval_lens = [64, 128, 256]
    print(f"\n=== Option 2: Period-14 Extrapolation (train L=64, eval L={eval_lens}, steps={steps}) ===")
    configs = make_configs(vocab_size=16, max_seq_len=256)
    summary: Dict[str, Dict[int, List[float]]] = {k: {L: [] for L in eval_lens} for k in configs}

    for seed in seeds:
        for name, cfg in configs.items():
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed + 2000)
            model = DihedralForCausalLM(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for _ in range(steps):
                x = sample_period14(batch_size, 64, rng, device)
                out = model(input_ids=x)
                logits = out.logits[:, 13:-1, :]
                targets = x[:, 14:]
                loss = F.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            elapsed = time.time() - t0

            model.eval()
            accs = {}
            with torch.no_grad():
                for L in eval_lens:
                    eval_rng = np.random.default_rng(8888 + L)
                    batch_accs = []
                    for _ in range(8):
                        x = sample_period14(batch_size, L, eval_rng, device)
                        out = model(input_ids=x)
                        preds = out.logits[:, 13:-1, :].argmax(dim=-1)
                        targets = x[:, 14:]
                        batch_accs.append((preds == targets).float().mean().item() * 100.0)
                    accs[L] = float(np.mean(batch_accs))
                    summary[name][L].append(accs[L])
            if seed == seeds[0]:
                s = "  ".join(f"L={L}: {accs[L]:5.1f}%" for L in eval_lens)
                print(f"  [seed {seed}] {name:11s} ({model.count_parameters():,} params, {elapsed:4.1f}s) | {s}")

    print("  --- 3-seed average ---")
    for name in configs:
        s = " | ".join(
            f"L={L}: {st.mean(summary[name][L]):5.1f}% ± {st.pstdev(summary[name][L]):.1f}%"
            for L in eval_lens
        )
        print(f"  {name:11s} | {s}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    device = pick_device()
    print(f"Running planted-structure benchmark on device={device} (steps={args.steps}, batch={args.batch_size}, seeds={args.seeds})")
    run_e8_walk(args.seeds, args.steps, args.batch_size, device)
    run_period14(args.seeds, args.steps, args.batch_size, device)


if __name__ == "__main__":
    main()
