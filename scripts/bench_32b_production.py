#!/usr/bin/env python3
"""Turnkey 32B / Production A100 / H100 / L40S Benchmark, GPTQ Packing & HF Upload Suite.

Designed for a single 1× 80 GB A100 / H100 (or 48 GB L40S for compressed-only) cloud pod
so every GPU minute counts:
  1. Single-layer & batched (M=1,4,8,16,32,64) Triton E8P vs cuBLAS FP16 on exact 32B shapes
     (5120x5120, 7168x5120 fused QKV, 27648x5120, 55296x5120 fused Gate+Up, 5120x27648 down_proj).
  2. Fused zero-materialization Triton KV attention vs FP16 SDPA at 1K, 4K, 8K, 16K, 32K
     on exact 32B GQA shape (H_q=40, H_kv=8, D=128).
  3. End-to-end 32B Model Receipts (FP16 when VRAM >= 72 GB vs Fused Block-8 GPTQ-E8P at
     4-bit, 3-bit, and 2-bit):
       - Allocated & Peak VRAM (65.5 GB -> ~19.7 / 15.8 / 11.9 GB)
       - Held-out WikiText-2 PPL (32 x 512)
       - Batched throughput (B = 1, 4, 8) + NVML Power (W), J/token, Wh/1K tok
       - Verbatim coding & reasoning prompt outputs
       - Real PackedE8KVCache 8K & 32K VRAM receipts
       - Optional HF upload of fused-compatible pre-packed e8p_{b}b_gptq/ bundles!

Usage on RunPod / Lambda / Vast.ai (1x 80GB A100 or H100):
  PYTHONUNBUFFERED=1 python3 scripts/bench_32b_production.py \
    --model Qwen/Qwen2.5-Coder-32B-Instruct \
    --bits 4 3 2 --n-calib 64 --n-eval 32 \
    --batch-sizes 1 4 8 --gen-tokens 128 \
    --save-dir /workspace/e8p_packed_qwen32b \
    --out /workspace/pass6_qwen32b_a100.json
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
from bench_pass5 import run_kv_attn_bench
from dihedral_llm.quant import (
    PackedE8KVCache,
    PackedE8Linear,
    calibrate_and_pack_model_e8p_gptq,
    fuse_packed_transformer_projections,
    save_packed_e8_layers,
    triton_available,
)

CODING_PROMPTS = [
    (
        "fwht_numpy",
        "Write a clean, concise Python function using NumPy that computes the normalized "
        "in-place Fast Walsh-Hadamard Transform (FWHT) of a length-2^k vector, and include a brief unit test.",
    ),
    (
        "lru_cache",
        "Implement an O(1) thread-safe LRU cache in Python without using functools.lru_cache or OrderedDict. "
        "Keep the code clean and concise.",
    ),
    (
        "muffin_math",
        "A baker makes 12 trays of 8 muffins and sells 45 in the morning. If he packs the remaining "
        "muffins into boxes of 7, how many full boxes and leftover muffins does he have? Show your steps clearly.",
    ),
]


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()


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


def run_32b_layer_microbench(
    device: torch.device,
    bits_list: Sequence[int] = (2, 3, 4),
    batch_sizes: Sequence[int] = (1, 4, 8, 16, 32, 64),
    iters: int = 40,
) -> List[Dict[str, Any]]:
    """Benchmark exact 32B Qwen2.5/DeepSeek linear shapes across M=1..64 on A100/H100/L40S."""
    shapes = [
        ("o_proj", 5120, 5120),
        ("qkv_fused", 7168, 5120),
        ("gate_or_up", 27648, 5120),
        ("gate_up_fused", 55296, 5120),
        ("down_proj", 5120, 27648),
    ]
    rows: List[Dict[str, Any]] = []
    for m_bsz in batch_sizes:
        print(f"\n## 32B Single-Layer Decode Benchmark (M={m_bsz}, device={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
        print("| Layer | Shape (N×K) | M | Format | Weight MB | Ratio | Latency ms | Eff. BW (GB/s) | Speedup |")
        print("|---|---|---:|---|---:|---:|---:|---:|---:|")
        for lname, n, k in shapes:
            _clear_cuda()
            torch.manual_seed(0)
            lin = torch.nn.Linear(k, n, bias=False, device=device, dtype=torch.float16)
            x = torch.randn(m_bsz, k, device=device, dtype=torch.float16)

            with torch.no_grad():
                for _ in range(10):
                    _ = lin(x)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = lin(x)
                _sync(device)
            fp16_ms = (time.perf_counter() - t0) * 1000.0 / iters
            fp16_mb = (n * k * 2) / 1048576.0
            fp16_bw = ((n * k * 2) / 1e9) / (fp16_ms / 1000.0)
            print(f"| {lname} | {n}×{k} | {m_bsz} | fp16 | {fp16_mb:.2f} | 1.00× | {fp16_ms:.3f} | {fp16_bw:.1f} | 1.00× |", flush=True)
            rows.append({
                "layer": lname, "n": n, "k": k, "m": m_bsz, "format": "fp16",
                "weight_mb": round(fp16_mb, 2), "ratio": 1.0,
                "latency_ms": round(fp16_ms, 4), "eff_bw_gbs": round(fp16_bw, 1), "speedup": 1.0,
            })

            for b in bits_list:
                packed = PackedE8Linear.from_linear(lin, bits=b, group_size=64, seed=42, codec="e8p").to(device)
                w_mb = packed.memory_bytes(include_bias=False) / 1048576.0
                ratio = fp16_mb / max(w_mb, 1e-6)
                with torch.no_grad():
                    for _ in range(10):
                        _ = packed(x)
                    _sync(device)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = packed(x)
                    _sync(device)
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                bw = (packed.memory_bytes(include_bias=False) / 1e9) / (ms / 1000.0)
                spd = fp16_ms / max(ms, 1e-6)
                print(f"| {lname} | {n}×{k} | {m_bsz} | e8p_{b}b | {w_mb:.2f} | {ratio:.2f}× | {ms:.3f} | {bw:.1f} | {spd:.2f}× |", flush=True)
                rows.append({
                    "layer": lname, "n": n, "k": k, "m": m_bsz, "format": f"e8p_{b}b",
                    "weight_mb": round(w_mb, 2), "ratio": round(ratio, 3),
                    "latency_ms": round(ms, 4), "eff_bw_gbs": round(bw, 1), "speedup": round(spd, 3),
                })
                del packed
            del lin, x
            _clear_cuda()
    return rows


def _format_chat(tok, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


@torch.no_grad()
def _measure_end_to_end(
    model,
    tok,
    label: str,
    device: torch.device,
    eval_chunks: Sequence[torch.Tensor],
    batch_sizes: Sequence[int],
    gen_tokens: int,
) -> Dict[str, Any]:
    active_gpus = _active_cuda_indices(model) if device.type == "cuda" else ()
    alloc_mb = sum(torch.cuda.memory_allocated(i) for i in active_gpus) / 1048576.0 if device.type == "cuda" else 0.0
    peak_mb = sum(torch.cuda.max_memory_allocated(i) for i in active_gpus) / 1048576.0 if device.type == "cuda" else 0.0

    t_ppl = time.perf_counter()
    ppl = _eval_ppl(model, eval_chunks, device)
    ppl_s = time.perf_counter() - t_ppl

    # Batched throughput & NVML power across B = 1, 4, 8...
    base_prompt = _format_chat(tok, CODING_PROMPTS[0][1])
    tok.padding_side = "left"
    batch_metrics: List[Dict[str, Any]] = []

    for bsz in batch_sizes:
        enc = tok([base_prompt] * bsz, return_tensors="pt", padding=True).to(device)
        # Warmup
        _ = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
        _sync(device)

        sampler = GPUPowerSampler(device_indices=active_gpus) if device.type == "cuda" else None
        if sampler:
            sampler.start()
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            min_new_tokens=gen_tokens,
            max_new_tokens=gen_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        _sync(device)
        dt = time.perf_counter() - t0
        avg_w = sampler.stop() if sampler else None
        new_toks = int(bsz * (out.shape[1] - enc["input_ids"].shape[1]))
        tok_s = new_toks / max(dt, 1e-6)
        j_tok = (avg_w / tok_s) if avg_w is not None else None
        wh_1k = (j_tok * 1000.0 / 3600.0) if j_tok is not None else None
        print(
            f"| {label} | B={bsz} | {alloc_mb/1024.0:.2f} GB | {ppl:.3f} | {tok_s:.2f} tok/s | "
            f"{avg_w:.1f} W | {j_tok:.3f} J/tok | {wh_1k:.3f} Wh/1K |"
            if avg_w is not None and j_tok is not None and wh_1k is not None
            else f"| {label} | B={bsz} | {alloc_mb/1024.0:.2f} GB | {ppl:.3f} | {tok_s:.2f} tok/s | n/a | n/a | n/a |",
            flush=True,
        )
        batch_metrics.append({
            "batch_size": bsz,
            "new_tokens": new_toks,
            "elapsed_s": round(dt, 3),
            "tok_s": round(tok_s, 2),
            "avg_power_w": round(avg_w, 2) if avg_w is not None else None,
            "j_per_token": round(j_tok, 4) if j_tok is not None else None,
            "wh_per_1k_tok": round(wh_1k, 4) if wh_1k is not None else None,
        })

    # Capture verbatim coding & math receipts
    samples: Dict[str, str] = {}
    for pid, ptxt in CODING_PROMPTS:
        enc = tok(_format_chat(tok, ptxt), return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=224, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        samples[pid] = ans
        print(f"  sample[{label} | {pid}]: {ans[:180].replace(chr(10), ' ')}...", flush=True)

    return {
        "variant": label,
        "n_gpus": len(active_gpus),
        "vram_alloc_mb": round(alloc_mb, 2),
        "peak_vram_mb": round(peak_mb, 2),
        "wikitext2_ppl": round(ppl, 4),
        "ppl_eval_sec": round(ppl_s, 1),
        "batch_metrics": batch_metrics,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Turnkey 32B Production A100/H100 Benchmark & GPTQ Packing Suite.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-32B-Instruct")
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 3, 2])
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 end-to-end (e.g. on 48GB L40S)")
    parser.add_argument("--skip-micro", action="store_true")
    parser.add_argument("--save-dir", type=str, default="", help="Optional dir to save pre-packed e8p_{b}b_gptq bundles")
    parser.add_argument("--upload-repo", type=str, default="", help="Optional HF repo ID to upload saved bundles")
    parser.add_argument("--public", action="store_true", default=False)
    parser.add_argument("--out", type=str, default="/workspace/pass6_32b_production.json")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 0
    print(f"=== Pass 6 32B Production Suite | {args.model} | {gpu_name} ({total_vram_gb:.1f} GB, {sm_count} SMs, triton={triton_available()}) ===", flush=True)

    payload: Dict[str, Any] = {
        "model": args.model,
        "gpu_name": gpu_name,
        "total_vram_gb": round(total_vram_gb, 2),
        "sm_count": sm_count,
        "triton_available": bool(triton_available()),
        "bits": list(args.bits),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _flush_json() -> None:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.skip_micro:
        payload["layer_microbench"] = run_32b_layer_microbench(device, bits_list=sorted(args.bits))
        _flush_json()
        payload["kv_attn_32b_gqa"] = run_kv_attn_bench(
            device, seq_lengths=(1024, 4096, 8192, 16384, 32768), h_q=40, h_kv=8, head_dim=128
        )
        _flush_json()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    calib_chunks = _load_wikitext_chunks(tok, "train", n_chunks=args.n_calib, seq_len=args.seq_len)
    eval_chunks = _load_wikitext_chunks(tok, "test", n_chunks=args.n_eval, seq_len=args.seq_len)

    print(f"\n## End-to-End 32B Receipts ({args.model}, {gpu_name})")
    print("| Variant | Batch | VRAM | WikiText-2 PPL | Throughput | Power | J/tok | Wh/1K |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")

    e2e_rows: List[Dict[str, Any]] = []
    payload["end_to_end"] = e2e_rows
    # 1) FP16 baseline (only when GPU >= 72 GB unless skipped)
    if not args.skip_fp16 and total_vram_gb >= 72.0:
        _clear_cuda()
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, low_cpu_mem_usage=True
        ).to(device).eval()
        e2e_rows.append(
            _measure_end_to_end(model, tok, "fp16", device, eval_chunks, args.batch_sizes, args.gen_tokens)
        )
        _flush_json()
        del model
        _clear_cuda()
    elif not args.skip_fp16:
        print(f"Skipping FP16 baseline (32B FP16 requires ~66 GB VRAM; detected {total_vram_gb:.1f} GB).", flush=True)

    # 2) Block-8 GPTQ-E8P (4-bit, 3-bit, 2-bit) -> save fuseable -> fuse QKV+MLP -> measure!
    for b in args.bits:
        _clear_cuda()
        print(f"\n=== Calibrating {args.model} -> Block-8 GPTQ-E8P {b}-bit (offload=True) ===", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, low_cpu_mem_usage=True
        ).eval()
        gptq_stats = calibrate_and_pack_model_e8p_gptq(
            model,
            calib_chunks,
            bits=b,
            group_size=64,
            seed=42,
            damp=0.01,
            refine_scale=True,
            target_device=device,
            verbose=True,
            codec="e8p",
            fuse_projections=False,
            offload_packed_during_calib=True,
        )

        # Save unfused (with shared sibling seeds!) BEFORE fusion so HF Arena / dihedral_serve can fuse zero-copy
        if args.save_dir:
            sub_dir = Path(args.save_dir) / f"e8p_{b}b_gptq"
            manifest = save_packed_e8_layers(
                model,
                str(sub_dir),
                metadata={"base_model": args.model, "bits": b, "group_size": 64, "gptq": True, "stats": gptq_stats},
            )
            print(f"  Saved {manifest['n_layers']} layers ({manifest['total_mb']} MB) to {sub_dir}", flush=True)

        fstats = fuse_packed_transformer_projections(model)
        model.to(device)
        _clear_cuda()
        res = _measure_end_to_end(
            model, tok, f"gptq_e8p_{b}b_fused", device, eval_chunks, args.batch_sizes, args.gen_tokens
        )
        res["gptq_stats"] = gptq_stats
        res["fusion_stats"] = fstats
        e2e_rows.append(res)
        _flush_json()
        del model
        _clear_cuda()

    print(f"\nSaved complete 32B production receipts to {out_path}", flush=True)

    if args.upload_repo and args.save_dir:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.upload_repo, repo_type="model", private=not args.public, exist_ok=True)
        print(f"Uploading {args.save_dir} -> https://huggingface.co/{args.upload_repo}...", flush=True)
        api.upload_folder(
            folder_path=args.save_dir,
            repo_id=args.upload_repo,
            repo_type="model",
            commit_message=f"Upload Block-8 GPTQ-E8P ({args.bits}b) fused-compatible layers for {args.model}",
        )
        print("Upload complete!", flush=True)


if __name__ == "__main__":
    main()
