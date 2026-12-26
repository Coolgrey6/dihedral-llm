#!/usr/bin/env python3
"""Pass 5 Master Benchmark Suite — Combining Pass 3 & Pass 4 Winners:
  1. --mode fusion : Fused QKV + Gate/Up PackedE8Linear (-43% launches) vs Unfused vs FP16
                     (real VRAM, tok/s, NVML Watts, J/token).
  2. --mode kv     : Real bit-packed PackedE8KVCache (2-bit & 3-bit E8P) real VRAM compression
                     ratio + WikiText-2 PPL + long-context (4K/8K/16K) memory scaling.
  3. --mode gptq   : Unified Block-8 GPTQ head-to-head (Note-17 gate):
                     FP16 vs GPTQ-E8P 3b vs GPTQ-E8P 2b vs GPTQ-rot_scalar 2b
                     vs GPTQ-E8S 1.75b vs GPTQ-E8S 1.50b vs GPTQ-BitNet 1.585b.

Usage (Kaggle GPU):
  python3 scripts/bench_pass5.py --model Qwen/Qwen2.5-3B-Instruct --modes fusion kv gptq --out /kaggle/working/pass5_qwen3b.json
  python3 scripts/bench_pass5.py --model meta-llama/Llama-3.1-8B-Instruct --modes fusion kv --out /kaggle/working/pass5_llama8b_full.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
for _p in (_SCRIPT_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_e8_kernel import GPUPowerSampler, _active_cuda_indices, _sync
from dihedral_llm.quant import (
    PackedE8KVCache,
    calibrate_and_pack_model_e8p_gptq,
    pack_model_linear_weights,
    packed_e8p_kv_attention,
)


def _load_wikitext_chunks(tokenizer, split: str, n_chunks: int, seq_len: int) -> List[torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(t for t in ds["text"] if t)
    ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    n_avail = min(n_chunks, ids.numel() // seq_len)
    return [ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_avail)]


@torch.no_grad()
def _eval_ppl(model, chunks: Sequence[torch.Tensor], device: torch.device) -> float:
    tot_nll = 0.0
    tot_tok = 0
    for ch in chunks:
        inp = ch.to(device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        n_tok = inp.numel() - inp.shape[0]
        tot_nll += float(out.loss.item()) * n_tok
        tot_tok += n_tok
    return math.exp(min(tot_nll / max(tot_tok, 1), 30.0))


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()


def run_fusion_bench(
    model_name: str,
    bits_list: Sequence[int],
    device: torch.device,
    gen_tokens: int = 128,
    runs: int = 2,
) -> List[Dict[str, Any]]:
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompt = "Explain why optimal sphere packing in 8 dimensions reduces rounding error in neural networks."
    use_auto_fp16 = device.type == "cuda" and torch.cuda.device_count() > 1

    print(f"\n## Pass 5 Pillar 1: Fused QKV+MLP vs Unfused vs FP16 ({model_name})")
    print("| Variant | GPUs | Linears | VRAM (MB) | tok/s | Power (W) | J/tok | Wh/1K |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    configs = [("fp16", 16, False)]
    for b in bits_list:
        configs.append((f"e8p_{b}b_unfused", b, False))
        configs.append((f"e8p_{b}b_fused", b, True))

    rows: List[Dict[str, Any]] = []
    for label, bits, fuse in configs:
        _clear_cuda()
        pack_stats: Dict[str, Any] = {}
        if label == "fp16":
            if use_auto_fp16:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
                ).eval()
            else:
                model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device).eval()
            n_lin = sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear))
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float16, low_cpu_mem_usage=True
            ).eval()
            pack_stats = pack_model_linear_weights(
                model,
                bits=bits,
                group_size=64,
                refine_scale=False,
                codec="e8p",
                target_device=torch.device("cuda:0") if device.type == "cuda" else device,
                fuse_projections=fuse,
                verbose=False,
            )
            n_lin = int(pack_stats.get("fused_packed_linears", pack_stats.get("n_layers", 0)))

        inp_dev = next(model.parameters()).device
        inp = tok(prompt, return_tensors="pt").to(inp_dev)
        active_gpus = _active_cuda_indices(model) if device.type == "cuda" else ()
        alloc_mb = (
            sum(torch.cuda.memory_allocated(i) for i in active_gpus) / 1048576.0
            if device.type == "cuda"
            else 0.0
        )

        with torch.no_grad():
            _ = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        _sync(device)

        sampler = GPUPowerSampler(device_indices=active_gpus) if device.type == "cuda" else None
        if sampler:
            sampler.start()
        t0 = time.perf_counter()
        tot_new = 0
        with torch.no_grad():
            for _ in range(runs):
                out = model.generate(
                    **inp,
                    min_new_tokens=gen_tokens,
                    max_new_tokens=gen_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                tot_new += out.shape[1] - inp["input_ids"].shape[1]
        _sync(device)
        dt = time.perf_counter() - t0
        avg_w = sampler.stop() if sampler else None
        tok_s = tot_new / max(dt, 1e-6)
        j_tok = (avg_w / tok_s) if avg_w else None
        wh_1k = (j_tok * 1000.0 / 3600.0) if j_tok else None

        print(
            f"| {label} | {len(active_gpus)} | {n_lin} | {alloc_mb:.1f} | {tok_s:.2f} | "
            f"{avg_w:.1f} | {j_tok:.3f} | {wh_1k:.3f} |"
            if avg_w is not None and j_tok is not None and wh_1k is not None
            else f"| {label} | 0 | {n_lin} | {alloc_mb:.1f} | {tok_s:.2f} | n/a | n/a | n/a |",
            flush=True,
        )
        rows.append({
            "variant": label,
            "n_gpus": len(active_gpus),
            "packed_linears": n_lin,
            "vram_mb": round(alloc_mb, 2),
            "tok_s": round(tok_s, 3),
            "avg_power_w": round(avg_w, 2) if avg_w else None,
            "j_per_token": round(j_tok, 4) if j_tok else None,
            "wh_per_1k_tok": round(wh_1k, 4) if wh_1k else None,
            "pack_stats": pack_stats,
        })
        del model
        _clear_cuda()
    return rows


def run_kv_bench(model_name: str, device: torch.device, seq_lengths: Sequence[int] = (1024, 4096, 8192)) -> Dict[str, Any]:
    """Measure REAL PackedE8KVCache GPU memory compression & WikiText-2 PPL."""
    tok = AutoTokenizer.from_pretrained(model_name)
    chunks = _load_wikitext_chunks(tok, "test", n_chunks=16, seq_len=512)
    _clear_cuda()
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, low_cpu_mem_usage=True).eval()
    # Pack weights to fused 3-bit E8P so even 8B fits comfortably on 1 T4 alongside long-context KV!
    pack_model_linear_weights(
        model,
        bits=3,
        group_size=64,
        refine_scale=False,
        codec="e8p",
        target_device=torch.device("cuda:0") if device.type == "cuda" else device,
        fuse_projections=True,
        verbose=False,
    )
    work_dev = next(model.parameters()).device

    print(f"\n## Pass 5 Pillar 2: Real Bit-Packed PackedE8KVCache ({model_name}, 3-bit fused weights)")
    print("| KV Format | Seq Len | FP16 KV MB | Real Packed KV MB | Ratio | WikiText-2 PPL (512) |")
    print("|---|---:|---:|---:|---:|---:|")

    out: Dict[str, Any] = {"model": model_name, "kv_rows": []}
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    head_dim = int(cfg.hidden_size // cfg.num_attention_heads)

    # Baseline FP16 KV PPL on the exact same 3-bit fused weights so KV delta is isolated cleanly
    fp16_kv_ppl = _eval_ppl(model, chunks, work_dev)
    fp16_bytes_per_tok = 2 * n_layers * n_kv_heads * head_dim * 2
    out["fp16_kv_wikitext2_ppl_512"] = round(fp16_kv_ppl, 4)
    print(
        f"| fp16_kv (baseline) | {seq_lengths[0]} | {(fp16_bytes_per_tok * seq_lengths[0]) / 1048576.0:.1f} | "
        f"{(fp16_bytes_per_tok * seq_lengths[0]) / 1048576.0:.1f} | 1.00× | {fp16_kv_ppl:.3f} |",
        flush=True,
    )

    for bits in (2, 3):
        # 1) Measure WikiText-2 PPL using incremental decode through real PackedE8KVCache
        tot_nll = 0.0
        tot_tok = 0
        with torch.no_grad():
            for ch in chunks:
                inp = ch.to(work_dev)
                kv = PackedE8KVCache(bits=bits, k_group_size=32, sink_tokens=4)
                # Prefill first half, decode second half in 32-token blocks to exercise K flushes & V packing
                step = 64
                logits_list = []
                for pos in range(0, inp.shape[1], step):
                    seg = inp[:, pos : pos + step]
                    res = model(input_ids=seg, past_key_values=kv, use_cache=True)
                    logits_list.append(res.logits)
                logits = torch.cat(logits_list, dim=1)
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    inp[:, 1:].reshape(-1),
                )
                n_tok = inp.numel() - 1
                tot_nll += float(loss.item()) * n_tok
                tot_tok += n_tok
        ppl = math.exp(min(tot_nll / max(tot_tok, 1), 30.0))

        # 2) Measure exact real allocated KV bytes at long context lengths (1K, 4K, 8K, ...)
        for slen in seq_lengths:
            kv_long = PackedE8KVCache(bits=bits, k_group_size=32, sink_tokens=4)
            with torch.no_grad():
                for l_idx in range(n_layers):
                    # Stream in 512-token chunks to simulate long-context filling without OOMing temp tensors
                    for pos in range(0, slen, 512):
                        t_seg = min(512, slen - pos)
                        ks = torch.randn(1, n_kv_heads, t_seg, head_dim, device=work_dev, dtype=torch.float16)
                        vs = torch.randn(1, n_kv_heads, t_seg, head_dim, device=work_dev, dtype=torch.float16)
                        kv_long.update(ks, vs, layer_idx=l_idx)
            fp16_mb = kv_long.fp16_equivalent_bytes() / 1048576.0
            real_mb = kv_long.memory_bytes() / 1048576.0
            ratio = kv_long.compression_ratio()
            ppl_str = f"{ppl:.3f}" if slen == seq_lengths[0] else "—"
            print(f"| e8p_kv_{bits}b | {slen} | {fp16_mb:.1f} | {real_mb:.1f} | {ratio:.2f}× | {ppl_str} |", flush=True)
            out["kv_rows"].append({
                "kv_bits": bits,
                "seq_len": slen,
                "fp16_kv_mb": round(fp16_mb, 2),
                "real_packed_kv_mb": round(real_mb, 2),
                "compression_ratio": round(ratio, 3),
                "wikitext2_ppl_512": round(ppl, 4),
            })
            del kv_long
            _clear_cuda()

    del model
    _clear_cuda()
    return out


def run_gptq_sub2bit_bench(
    model_name: str,
    device: torch.device,
    n_calib: int = 64,
    n_eval: int = 32,
    seq_len: int = 512,
) -> Dict[str, Any]:
    """Pillar 3 Note-17 Head-to-Head: Block-8 GPTQ on E8P 2b/3b & E8S 1.5b/1.75b vs matched controls."""
    tok = AutoTokenizer.from_pretrained(model_name)
    calib_chunks = _load_wikitext_chunks(tok, "train", n_chunks=n_calib, seq_len=seq_len)
    eval_chunks = _load_wikitext_chunks(tok, "test", n_chunks=n_eval, seq_len=seq_len)
    work_dev = torch.device("cuda:0") if device.type == "cuda" else device

    print(f"\n## Pass 5 Pillar 3: Block-8 GPTQ Head-to-Head ({model_name}, {n_calib} calib / {n_eval} test chunks)")
    print("| Method | Codec | Payload bpp | Total bpp | H-Err Cut vs RTN | WikiText-2 PPL | Time |")
    print("|---|---|---:|---:|---:|---:|---:|")

    trials = [
        ("fp16", "fp16", 16.0, 16.0),
        ("gptq_e8p_3b", "e8p", 3.0, 3.25),
        ("gptq_e8p_2b", "e8p", 2.0, 2.25),
        ("gptq_rot_scalar_2b", "rot_scalar", 2.0, 2.25),
        ("gptq_e8s_1.75b", "e8s", 1.75, 2.00),
        ("gptq_e8s_1.50b", "e8s", 1.5, 1.75),
        ("gptq_bitnet_1.585b", "rht_bitnet", 1.585, 1.835),
    ]
    rows: List[Dict[str, Any]] = []
    for name, codec, pay_b, tot_b in trials:
        _clear_cuda()
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, low_cpu_mem_usage=True).eval()
        if codec == "fp16":
            model.to(work_dev)
            h_red = 0.0
        else:
            st = calibrate_and_pack_model_e8p_gptq(
                model,
                calib_chunks,
                bits=pay_b,
                group_size=64,
                seed=42,
                damp=0.01,
                refine_scale=True,
                target_device=work_dev,
                verbose=False,
                codec=codec,
                fuse_projections=(codec == "e8p"),
            )
            h_red = float(st["h_err_reduction_pct"])
        ppl = _eval_ppl(model, eval_chunks, work_dev)
        dt = time.perf_counter() - t0
        print(f"| {name} | {codec} | {pay_b:.3f} | {tot_b:.3f} | {h_red:+.1f}% | {ppl:.3f} | {dt:.1f}s |", flush=True)
        rows.append({
            "name": name,
            "codec": codec,
            "payload_bpp": pay_b,
            "total_bpp": tot_b,
            "h_err_reduction_pct": round(h_red, 2),
            "wikitext2_ppl": round(ppl, 4),
            "elapsed_sec": round(dt, 1),
        })
        del model
        _clear_cuda()
    return {"model": model_name, "n_calib": n_calib, "n_eval": n_eval, "rows": rows}


def run_kv_attn_bench(
    device: torch.device,
    seq_lengths: Sequence[int] = (1024, 4096, 8192, 16384),
    h_q: int = 32,
    h_kv: int = 8,
    head_dim: int = 128,
    iters: int = 50,
) -> Dict[str, Any]:
    """Benchmark fused zero-materialization Triton `packed_e8p_kv_attention` vs FP16 SDPA (Llama-3.1-8B GQA)."""
    print(f"\n## Pass 5 Pillar 2b: Fused Zero-Materialization KV Attention vs FP16 SDPA (H_q={h_q}, H_kv={h_kv}, D={head_dim})")
    print("| Seq Len | Format | KV Layer MB | Ratio | Latency (ms) | Speedup vs FP16 |")
    print("|---:|---|---:|---:|---:|---:|")
    rows: List[Dict[str, Any]] = []
    gqa = h_q // h_kv

    for slen in seq_lengths:
        _clear_cuda()
        torch.manual_seed(42)
        q = torch.randn(1, h_q, 1, head_dim, device=device, dtype=torch.float16)
        k_fp16 = torch.randn(1, h_kv, slen, head_dim, device=device, dtype=torch.float16)
        v_fp16 = torch.randn(1, h_kv, slen, head_dim, device=device, dtype=torch.float16)

        # Reference FP16 SDPA (PyTorch 2.x GQA enable_gqa or repeat_interleave)
        k_exp = k_fp16.repeat_interleave(gqa, dim=1)
        v_exp = v_fp16.repeat_interleave(gqa, dim=1)
        with torch.no_grad():
            for _ in range(10):
                _ = torch.nn.functional.scaled_dot_product_attention(q, k_exp, v_exp)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = torch.nn.functional.scaled_dot_product_attention(q, k_exp, v_exp)
            _sync(device)
        fp16_ms = (time.perf_counter() - t0) * 1000.0 / iters
        fp16_mb = (k_fp16.numel() * 2 + v_fp16.numel() * 2) / 1048576.0
        print(f"| {slen} | fp16_sdpa | {fp16_mb:.2f} | 1.00× | {fp16_ms:.3f} | 1.00× |", flush=True)
        rows.append({"seq_len": slen, "format": "fp16_sdpa", "kv_mb": round(fp16_mb, 3), "ratio": 1.0, "ms": round(fp16_ms, 4), "speedup": 1.0})
        del k_exp, v_exp

        for bits in (2, 3):
            cache = PackedE8KVCache(bits=bits, k_group_size=32, sink_tokens=4, center=True, seed=42)
            cache.update(k_fp16, v_fp16, layer_idx=0)
            with torch.no_grad():
                for _ in range(10):
                    _ = packed_e8p_kv_attention(q, cache, layer_idx=0)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = packed_e8p_kv_attention(q, cache, layer_idx=0)
                _sync(device)
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            kv_mb = cache.memory_bytes() / 1048576.0
            ratio = cache.compression_ratio()
            spd = fp16_ms / max(ms, 1e-6)
            print(f"| {slen} | e8p_kv_{bits}b_fused | {kv_mb:.2f} | {ratio:.2f}× | {ms:.3f} | {spd:.2f}× |", flush=True)
            rows.append({
                "seq_len": slen,
                "format": f"e8p_kv_{bits}b_fused",
                "kv_mb": round(kv_mb, 3),
                "ratio": round(ratio, 3),
                "ms": round(ms, 4),
                "speedup": round(spd, 3),
            })
            del cache
        del q, k_fp16, v_fp16
        _clear_cuda()
    return {"h_q": h_q, "h_kv": h_kv, "head_dim": head_dim, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 5 Master Benchmark (Fusion, Real Packed KV, Fused KV Attn, Sub-2b/2b GPTQ).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--modes", nargs="+", choices=["fusion", "kv", "kv_attn", "gptq"], default=["fusion", "kv", "gptq"])
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=32)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload: Dict[str, Any] = {
        "model": args.model,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if "fusion" in args.modes:
        payload["fusion"] = run_fusion_bench(args.model, args.bits, device, args.gen_tokens, args.runs)
    if "kv" in args.modes:
        payload["kv"] = run_kv_bench(args.model, device)
    if "kv_attn" in args.modes:
        payload["kv_attn"] = run_kv_attn_bench(device)
    if "gptq" in args.modes:
        payload["gptq"] = run_gptq_sub2bit_bench(args.model, device, args.n_calib, args.n_eval)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved Pass 5 results to {args.out}")


if __name__ == "__main__":
    main()
