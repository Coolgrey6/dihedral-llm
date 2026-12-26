#!/usr/bin/env python3
"""Benchmark Pass 4 sub-2-bit E8S (1.50 bpp & 1.75 bpp, coupled D4xD4 LUT) on GPU:
  1. Single-layer CUDA Triton kernel latency, effective BW, and speedup vs FP16 across M=1..32.
  2. Zero-shot LLM WikiText-2 PPL (Note-17 head-to-head vs 1.585 bpp RHT-BitNet ternary & 2.00 bpp E8P).

Usage:
  python3 scripts/bench_e8s_sub2bit.py --model Qwen/Qwen2.5-3B-Instruct --out /kaggle/working/e8s_sub2bit_t4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from dihedral_llm.quant import (
    PackedE8Linear,
    PackedE8SLinear,
    pack_e8p_weight,
    pack_e8s_weight,
    rht_forward,
    rht_inverse,
    triton_available,
    unpack_e8p_weight,
    unpack_e8s_weight,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench_e8s_layers(
    shapes: Sequence[Tuple[int, int]],
    batch_sizes: Sequence[int],
    device: torch.device,
    group_size: int = 64,
    warmup: int = 10,
    iters: int = 50,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    print(f"\n## Pass 4 E8S-1.5b (256-B LUT) Layer Benchmark (device={device}, triton={triton_available()})")
    print("| Shape (N×K) | M | Format | Weight MB | Ratio | Latency ms | Eff. BW (GB/s) | Speedup |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")

    for batch_m in batch_sizes:
        for n, k in shapes:
            torch.manual_seed(0)
            lin = nn.Linear(k, n, bias=False).to(device=device, dtype=dtype)
            x = torch.randn(batch_m, k, device=device, dtype=dtype)
            fp16_bytes = n * k * 2

            for _ in range(warmup):
                _ = lin(x)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = lin(x)
            _sync(device)
            fp16_ms = (time.perf_counter() - t0) * 1000.0 / iters
            fp16_bw = (fp16_bytes / 1e9) / (fp16_ms / 1e3)
            print(f"| {n}×{k} | {batch_m} | fp16 | {fp16_bytes/1048576:.2f} | 1.00× | {fp16_ms:.3f} | {fp16_bw:.1f} | 1.00× |")
            rows.append({
                "shape": f"{n}x{k}", "batch_m": int(batch_m), "format": "fp16",
                "weight_mb": round(fp16_bytes / 1048576.0, 2), "compression_ratio": 1.0,
                "latency_ms": round(fp16_ms, 4), "effective_bw_gbs": round(fp16_bw, 2), "speedup_vs_fp16": 1.0,
            })

            plin = PackedE8SLinear.from_linear(lin, bits=1.5, group_size=group_size, refine_scale=False)
            w_bytes = plin.memory_bytes(include_bias=False)
            ratio = fp16_bytes / w_bytes
            for _ in range(warmup):
                _ = plin(x)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = plin(x)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            bw = (w_bytes / 1e9) / (ms / 1e3)
            sp = fp16_ms / ms
            print(f"| {n}×{k} | {batch_m} | e8s_1.5b | {w_bytes/1048576:.2f} | {ratio:.2f}× | {ms:.3f} | {bw:.1f} | {sp:.2f}× |")
            rows.append({
                "shape": f"{n}x{k}", "batch_m": int(batch_m), "format": "e8s_1.5b",
                "weight_mb": round(w_bytes / 1048576.0, 2), "compression_ratio": round(ratio, 3),
                "latency_ms": round(ms, 4), "effective_bw_gbs": round(bw, 2), "speedup_vs_fp16": round(sp, 3),
            })
    return rows


@torch.no_grad()
def _quantize_rht_bitnet_ternary(w: torch.Tensor, group_size: int = 64, seed: int = 42) -> torch.Tensor:
    """Matched 1.585 bpp RHT + optimal per-group Gaussian ternary scalar ({-1.224, 0, +1.224} * rms)."""
    orig_shape = w.shape
    n, k = orig_shape
    pad = (group_size - (k % group_size)) % group_size
    wp = torch.nn.functional.pad(w.float(), (0, pad)) if pad else w.float()
    w_rot = rht_forward(wp, block_size=group_size, seed=seed)
    wg = w_rot.reshape(n, -1, group_size)
    rms = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    yn = wg / rms
    q = torch.where(yn.abs() < 0.612003, torch.zeros_like(yn), yn.sign() * 1.224006) * rms
    w_hat = rht_inverse(q.reshape_as(w_rot), block_size=group_size, seed=seed)
    if pad:
        w_hat = w_hat[..., :-pad]
    return w_hat.reshape(orig_shape).to(w.dtype)


@torch.no_grad()
def _eval_wikitext_ppl(model: nn.Module, chunks: List[torch.Tensor], device: torch.device) -> float:
    tot_nll = 0.0
    tot_tok = 0
    for ch in chunks:
        inp = ch.to(device)
        out = model(input_ids=inp, labels=inp)
        n_tok = inp.numel() - inp.shape[0]
        tot_nll += float(out.loss.item()) * n_tok
        tot_tok += n_tok
    return math.exp(min(tot_nll / max(tot_tok, 1), 30.0))


@torch.no_grad()
def bench_llm_sub2bit_ppl(
    model_name: str,
    device: torch.device,
    group_size: int = 64,
    n_chunks: int = 32,
    seq_len: int = 512,
    refine_scale: bool = True,
) -> Dict[str, object]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in ds["text"] if t)
    ids = tok(text, return_tensors="pt")["input_ids"][0]
    chunks = [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(min(n_chunks, ids.numel() // seq_len))]

    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()

    # Save clean CPU FP16 copies of eligible Linear weights so all methods run on identical baseline
    targets: List[Tuple[int, str, nn.Linear, torch.Tensor]] = []
    for idx, (name, mod) in enumerate(model.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] != "lm_head":
            targets.append((idx, name, mod, mod.weight.detach().cpu().clone()))

    print(f"\n## Zero-Shot Sub-2-Bit Weight Quantization PPL ({model_name}, G={group_size}, refine={refine_scale}, {len(targets)} layers)")
    print("| Method | Payload bpp | Total bpp (w/ G=64 FP16) | WikiText-2 PPL | Time |")
    print("|---|---:|---:|---:|---:|")

    out: Dict[str, object] = {"model": model_name, "group_size": group_size, "n_layers": len(targets), "methods": {}}

    methods = [
        ("fp16", 16.0, 16.0),
        ("rht_bitnet_1.585b", 1.585, 1.835),
        ("e8s_1.5b", 1.500, 1.750),
        ("e8s_1.75b", 1.750, 2.000),
        ("e8p_2b", 2.000, 2.250),
    ]
    for m_name, pay_bpp, tot_bpp in methods:
        t0 = time.perf_counter()
        for idx, _, mod, w_cpu in targets:
            w_dev = w_cpu.to(device=device, dtype=dtype)
            if m_name == "fp16":
                mod.weight.copy_(w_dev)
            elif m_name == "rht_bitnet_1.585b":
                mod.weight.copy_(_quantize_rht_bitnet_ternary(w_dev, group_size=group_size, seed=42 + idx))
            elif m_name == "e8s_1.5b":
                p, sc, sh, pad = pack_e8s_weight(w_dev, bits=1.5, group_size=group_size, seed=42 + idx, refine_scale=refine_scale)
                mod.weight.copy_(unpack_e8s_weight(p, sc, bits=1.5, group_size=group_size, orig_shape=sh, pad=pad, seed=42 + idx, out_dtype=dtype))
            elif m_name == "e8s_1.75b":
                p, sc, sh, pad = pack_e8s_weight(w_dev, bits=1.75, group_size=group_size, seed=42 + idx, refine_scale=refine_scale)
                mod.weight.copy_(unpack_e8s_weight(p, sc, bits=1.75, group_size=group_size, orig_shape=sh, pad=pad, seed=42 + idx, out_dtype=dtype))
            elif m_name == "e8p_2b":
                p, a, sc, sh, pad = pack_e8p_weight(w_dev, bits=2, group_size=group_size, seed=42 + idx, refine_scale=refine_scale)
                mod.weight.copy_(unpack_e8p_weight(p, a, sc, bits=2, group_size=group_size, orig_shape=sh, pad=pad, seed=42 + idx, out_dtype=dtype))
        ppl = _eval_wikitext_ppl(model, chunks, device)
        dt = time.perf_counter() - t0
        print(f"| {m_name} | {pay_bpp:.3f} | {tot_bpp:.3f} | {ppl:.3f} | {dt:.1f}s |", flush=True)
        out["methods"][m_name] = {"payload_bpp": pay_bpp, "total_bpp": tot_bpp, "wikitext2_ppl": round(ppl, 4), "elapsed_sec": round(dt, 2)}

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Pass 4 E8S sub-2-bit kernels & zero-shot LLM PPL.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--layers-only", action="store_true")
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload: Dict[str, object] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "triton_available": triton_available(),
        "layers": bench_e8s_layers(
            [(4096, 4096), (11008, 4096), (14336, 4096)],
            args.batch_sizes,
            device,
            group_size=args.group_size,
        ),
    }
    if not args.layers_only:
        payload["llm_ppl"] = bench_llm_sub2bit_ppl(
            args.model,
            device,
            group_size=args.group_size,
            refine_scale=not args.no_refine,
        )

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
