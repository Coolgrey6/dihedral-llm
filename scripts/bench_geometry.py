#!/usr/bin/env python3
"""Head-to-head benchmark on structured & length-extrapolation tasks.

Compares parameter-matched Vanilla Baseline vs ClockRoPE-only vs Light Geometry
(ClockRoPE + chi/crossing attention bias + WindowCycle + ClockGate) on:
  1. Modular running sum (mod 8) with 1x / 2x / 4x length extrapolation
  2. Associative key-value recall with 1x / 2x / 3x length extrapolation
  3. Sequence copying with 1x / 2x / 3x length extrapolation
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.models.config import DihedralConfig
from dihedral_llm.models.modeling import DihedralForCausalLM


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_models(vocab_size: int, max_seq_len: int, d_model: int = 128, n_layers: int = 4, n_heads: int = 4) -> Dict[str, DihedralConfig]:
    d_ff = d_model * 4
    base = DihedralConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        dropout=0.0,
        tie_embeddings=True,
        use_geometry=False,
        use_soft_quant=False,
        use_geom_attn_bias=False,
        use_clock_gate=False,
        use_parity_gate=False,
        use_graph_mp=False,
        use_fold=False,
    )
    clock_rope = DihedralConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        dropout=0.0,
        tie_embeddings=True,
        use_geometry=True,
        use_soft_quant=False,
        use_geom_attn_bias=False,
        use_clock_gate=True,
        use_parity_gate=False,
        use_graph_mp=False,
        use_fold=False,
        use_ladder=True,
        use_clock_rope=True,
        clock_gate_scale=0.15,
    )
    # Trim d_ff slightly so LightGeom has <= Baseline params
    light_geom = DihedralConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff - 16,
        max_seq_len=max_seq_len,
        dropout=0.0,
        tie_embeddings=True,
        use_geometry=True,
        use_soft_quant=False,
        use_geom_attn_bias=True,
        use_clock_gate=True,
        use_parity_gate=False,
        use_graph_mp=False,
        use_fold=False,
        use_ladder=True,
        use_chi_bias=True,
        use_crossing_bias=True,
        use_window_cycle=True,
        use_clock_rope=True,
        geom_bias_scale=0.15,
        clock_gate_scale=0.15,
        ladder_scale=0.10,
    )
    return {"baseline": base, "clock_rope": clock_rope, "light_geom": light_geom}


# ---------------------------------------------------------------------------
# Task 1: Modular running sum (mod 8)
# Format: [BOS, x_0, x_1, ..., x_{L-1}, SEP, s_0, s_1, ..., s_{L-1}]
# where s_i = (x_0 + ... + x_i) mod 8. Loss/acc evaluated on s_0..s_{L-1}.
# ---------------------------------------------------------------------------
def gen_mod_sum(batch_size: int, length: int, gen: torch.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    BOS, SEP, OFFSET = 1, 2, 4  # digits 0..7 -> tokens 4..11
    x = torch.randint(0, 8, (batch_size, length), generator=gen)
    s = torch.cumsum(x, dim=1) % 8
    bos = torch.full((batch_size, 1), BOS, dtype=torch.long)
    sep = torch.full((batch_size, 1), SEP, dtype=torch.long)
    seq = torch.cat([bos, x + OFFSET, sep, s + OFFSET], dim=1)
    # Mask everything before the target s_0..s_{L-1}
    mask = torch.zeros_like(seq, dtype=torch.bool)
    mask[:, length + 2 :] = True
    return seq.to(device), mask.to(device)


# ---------------------------------------------------------------------------
# Task 2: Associative Recall (Key-Value Retrieval)
# Format: [BOS, k_1, v_1, ..., k_P, v_P, SEP, q_k, q_v]
# Predict q_v given q_k.
# ---------------------------------------------------------------------------
def gen_assoc_recall(batch_size: int, n_pairs: int, gen: torch.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    BOS, SEP = 1, 2
    n_keys, n_vals = 48, 16
    KEY_OFF, VAL_OFF = 4, 4 + n_keys
    seqs = []
    for _ in range(batch_size):
        keys = torch.randperm(n_keys, generator=gen)[:n_pairs]
        vals = torch.randint(0, n_vals, (n_pairs,), generator=gen)
        q_idx = int(torch.randint(0, n_pairs, (1,), generator=gen).item())
        pairs = torch.stack([keys + KEY_OFF, vals + VAL_OFF], dim=1).reshape(-1)
        row = torch.cat([
            torch.tensor([BOS], dtype=torch.long),
            pairs,
            torch.tensor([SEP, keys[q_idx] + KEY_OFF, vals[q_idx] + VAL_OFF], dtype=torch.long),
        ])
        seqs.append(row)
    seq = torch.stack(seqs, dim=0)
    mask = torch.zeros_like(seq, dtype=torch.bool)
    mask[:, -1] = True
    return seq.to(device), mask.to(device)


# ---------------------------------------------------------------------------
# Task 3: Sequence Copy
# Format: [BOS, x_0, ..., x_{L-1}, SEP, x_0, ..., x_{L-1}]
# ---------------------------------------------------------------------------
def gen_copy(batch_size: int, length: int, gen: torch.Generator, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    BOS, SEP, OFFSET = 1, 2, 4
    x = torch.randint(0, 16, (batch_size, length), generator=gen) + OFFSET
    bos = torch.full((batch_size, 1), BOS, dtype=torch.long)
    sep = torch.full((batch_size, 1), SEP, dtype=torch.long)
    seq = torch.cat([bos, x, sep, x], dim=1)
    mask = torch.zeros_like(seq, dtype=torch.bool)
    mask[:, length + 2 :] = True
    return seq.to(device), mask.to(device)


def masked_loss_and_acc(model: DihedralForCausalLM, seq: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, float]:
    out = model(input_ids=seq)
    logits = out.logits[:, :-1, :]
    targets = seq[:, 1:]
    tmask = mask[:, 1:]
    sel_logits = logits[tmask]
    sel_targets = targets[tmask]
    loss = F.cross_entropy(sel_logits, sel_targets)
    acc = (sel_logits.argmax(dim=-1) == sel_targets).float().mean().item()
    return loss, acc


def run_task(
    task_name: str,
    gen_fn: Callable,
    train_len: int,
    eval_lens: List[int],
    vocab_size: int,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Dict[int, float]]:
    print(f"\n=== Task: {task_name} (train_len={train_len}, eval_lens={eval_lens}, steps={steps}) ===")
    max_seq = max(eval_lens) * 2 + 8
    configs = make_models(vocab_size=vocab_size, max_seq_len=max_seq)
    results: Dict[str, Dict[int, float]] = {}

    for name, cfg in configs.items():
        torch.manual_seed(seed)
        model = DihedralForCausalLM(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        train_gen = torch.Generator().manual_seed(seed + 100)

        t0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            seq, mask = gen_fn(batch_size, train_len, train_gen, device)
            loss, _ = masked_loss_and_acc(model, seq, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        elapsed = time.time() - t0

        model.eval()
        accs: Dict[int, float] = {}
        with torch.no_grad():
            for L in eval_lens:
                eval_gen = torch.Generator().manual_seed(9999 + L)
                tot_acc = 0.0
                n_batches = 8
                for _ in range(n_batches):
                    seq, mask = gen_fn(batch_size, L, eval_gen, device)
                    _, acc = masked_loss_and_acc(model, seq, mask)
                    tot_acc += acc
                accs[L] = tot_acc / n_batches

        acc_str = "  ".join(f"L={L}: {accs[L]*100:5.1f}%" for L in eval_lens)
        print(f"  {name:11s} ({model.count_parameters():,} params, {elapsed:4.1f}s) | {acc_str}")
        results[name] = accs
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = pick_device()
    print(f"Running geometry benchmark on device={device} (steps={args.steps}, batch={args.batch_size}, seed={args.seed})")

    run_task("Modular Running Sum (mod 8)", gen_mod_sum, train_len=24, eval_lens=[24, 48, 72], vocab_size=16, steps=args.steps, batch_size=args.batch_size, seed=args.seed, device=device)
    run_task("Associative Recall (KV)", gen_assoc_recall, train_len=12, eval_lens=[12, 24, 36], vocab_size=72, steps=args.steps, batch_size=args.batch_size, seed=args.seed, device=device)
    run_task("Sequence Copy", gen_copy, train_len=16, eval_lens=[16, 32, 48], vocab_size=24, steps=args.steps, batch_size=args.batch_size, seed=args.seed, device=device)


if __name__ == "__main__":
    main()
