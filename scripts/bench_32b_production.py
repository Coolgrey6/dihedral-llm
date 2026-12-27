#!/usr/bin/env python3
"""Turnkey 70B / 32B Production A100 / H100 / L40S Benchmark, GPTQ Packing & HF Upload Suite.

Supports BOTH:
  - 70B Flagship (`meta-llama/Llama-3.3-70B-Instruct`):
      * On 2× 80 GB A100/H100: runs FP16 (`~141 GB`) via `device_map="auto"` across 2 GPUs,
        then compresses to 4-bit (~40.6 GB), 3-bit (~32.0 GB), and/or 2-bit (~23.5 GB) Fused
        Block-8 GPTQ-E8P on ONE SINGLE GPU (`2× -> 1× A100/H100` measured NVML Watts & J/tok!).
      * On 1× 80 GB A100/H100 or 1× 48 GB L40S: pass `--skip-fp16` to run compressed 1-GPU receipts.
  - 32B Flagship (`Qwen/Qwen2.5-Coder-32B-Instruct`, `DeepSeek-R1-Distill-Qwen-32B`):
      * Runs FP16 (`~65.5 GB`) + 4b/3b/2b side-by-side on a single 1× 80 GB A100/H100.

Automatically reads exact linear & GQA dimensions from `AutoConfig.from_pretrained(model)`
and saves incremental JSON receipts after every stage.

Usage (2× 80 GB A100/H100 for Llama-3.3-70B-Instruct 2× -> 1× NVML receipts):
  PYTHONUNBUFFERED=1 python3 scripts/bench_32b_production.py \
    --model meta-llama/Llama-3.3-70B-Instruct \
    --bits 4 3 --n-calib 64 --n-eval 32 \
    --batch-sizes 1 4 8 --gen-tokens 128 \
    --save-dir /workspace/e8p_packed_llama70b \
    --out /workspace/pass6_llama70b_a100.json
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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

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


def run_layer_microbench(
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
    n_heads: int,
    n_kv_heads: int,
    bits_list: Sequence[int] = (2, 3, 4),
    batch_sizes: Sequence[int] = (1, 4, 8, 16, 32, 64),
    iters: int = 40,
) -> List[Dict[str, Any]]:
    """Benchmark exact target model linear shapes across M=1..64 on A100/H100/L40S."""
    head_dim = hidden_size // n_heads
    qkv_out = hidden_size + 2 * (n_kv_heads * head_dim)
    shapes = [
        ("o_proj", hidden_size, hidden_size),
        ("qkv_fused", qkv_out, hidden_size),
        ("gate_or_up", intermediate_size, hidden_size),
        ("gate_up_fused", 2 * intermediate_size, hidden_size),
        ("down_proj", hidden_size, intermediate_size),
    ]
    rows: List[Dict[str, Any]] = []
    for m_bsz in batch_sizes:
        print(f"\n## Single-Layer Decode Benchmark (M={m_bsz}, device={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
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
    inp_dev = next(model.parameters()).device
    active_gpus = _active_cuda_indices(model) if device.type == "cuda" else ()
    alloc_mb = sum(torch.cuda.memory_allocated(i) for i in active_gpus) / 1048576.0 if device.type == "cuda" else 0.0
    peak_mb = sum(torch.cuda.max_memory_allocated(i) for i in active_gpus) / 1048576.0 if device.type == "cuda" else 0.0

    t_ppl = time.perf_counter()
    ppl = _eval_ppl(model, eval_chunks, inp_dev)
    ppl_s = time.perf_counter() - t_ppl

    # Batched throughput & NVML power across B = 1, 4, 8...
    base_prompt = _format_chat(tok, CODING_PROMPTS[0][1])
    tok.padding_side = "left"
    batch_metrics: List[Dict[str, Any]] = []

    for bsz in batch_sizes:
        enc = tok([base_prompt] * bsz, return_tensors="pt", padding=True).to(inp_dev)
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
            f"| {label} | {len(active_gpus)} GPU | B={bsz} | {alloc_mb/1024.0:.2f} GB | {ppl:.3f} | {tok_s:.2f} tok/s | "
            f"{avg_w:.1f} W | {j_tok:.3f} J/tok | {wh_1k:.3f} Wh/1K |"
            if avg_w is not None and j_tok is not None and wh_1k is not None
            else f"| {label} | 0 GPU | B={bsz} | {alloc_mb/1024.0:.2f} GB | {ppl:.3f} | {tok_s:.2f} tok/s | n/a | n/a | n/a |",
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
        enc = tok(_format_chat(tok, ptxt), return_tensors="pt").to(inp_dev)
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


def _write_hf_model_card(
    save_dir: Path,
    base_model: str,
    repo_id: str,
    bits_list: Sequence[int],
    e2e_rows: Sequence[Dict[str, Any]],
    gpu_name: str,
    donate_url: str,
) -> None:
    """Write a license-compliant Hugging Face model card (Llama-3.3/3.1 or Apache-2.0) and copy upstream LICENSE files."""
    low = base_model.lower()
    if "llama-3.3" in low:
        lic, notice = "llama3.3", "**Built with Meta Llama 3.3.** Derivative weights remain subject to the Meta Llama 3.3 Community License."
    elif "llama-3.1" in low or "llama-3.2" in low:
        lic, notice = "llama3.1", "**Built with Meta Llama 3.1.** Derivative weights remain subject to the Meta Llama 3.1 Community License."
    else:
        lic, notice = "apache-2.0", f"Derived from [`{base_model}`](https://huggingface.co/{base_model}) under its upstream open license."

    # Copy upstream LICENSE / USE_POLICY files from HF Hub when available (required by Meta Llama licenses)
    try:
        from huggingface_hub import hf_hub_download

        for fn in ("LICENSE", "USE_POLICY.md", "USE_POLICY", "NOTICE"):
            try:
                src = hf_hub_download(repo_id=base_model, filename=fn)
                (save_dir / fn).write_bytes(Path(src).read_bytes())
            except Exception:
                pass
    except Exception:
        pass

    rows_md = []
    for r in e2e_rows:
        b1 = next((bm for bm in r.get("batch_metrics", []) if bm.get("batch_size") == 1), None)
        tps = f"{b1['tok_s']:.2f}" if b1 else "—"
        pwr = f"{b1['avg_power_w']:.1f} W" if (b1 and b1.get("avg_power_w")) else "—"
        jtk = f"{b1['j_per_token']:.3f}" if (b1 and b1.get("j_per_token")) else "—"
        rows_md.append(
            f"| `{r['variant']}` | {r['n_gpus']} | {r['vram_alloc_mb']/1024.0:.2f} GB | {r['wikitext2_ppl']:.3f} | {tps} | {pwr} | {jtk} |"
        )
    table_block = (
        "| Variant | GPUs | Alloc VRAM | WikiText-2 PPL | B=1 tok/s | Power | J/token |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(rows_md)
        if rows_md
        else "_See benchmark JSON receipts._"
    )
    first_b = bits_list[0] if bits_list else 3
    card = f"""---
base_model: {base_model}
license: {lic}
tags:
  - quantization
  - e8-lattice
  - gptq
  - triton
  - dihedral-e8
---

# Dihedral-E₈ Block-8 `GPTQ-E8P` Packed Weights for `{base_model}`

Pre-packed 2 KiB L1-resident **`E8P`** bit-packed linear bundles (`bits={list(bits_list)}`, `group_size=64`, Block-8 Cholesky GPTQ calibrated with shared sibling seeds for zero-copy QKV + Gate/Up fusion) built with [`Coolgrey6/dihedral-llm`](https://github.com/Coolgrey6/dihedral-llm).

## Measured Hardware Receipts ({gpu_name})

{table_block}

## Quickstart: Download & Serve (OpenAI-Compatible API)

```bash
pip install git+https://github.com/Coolgrey6/dihedral-llm.git huggingface_hub safetensors
huggingface-cli download {repo_id or '<repo-id>'} --include "e8p_{first_b}b_gptq/*" --local-dir ./e8p_bundle
python3 scripts/dihedral_serve.py \\
  --model {base_model} --packed-dir ./e8p_bundle/e8p_{first_b}b_gptq --bits {first_b} --fuse --port 8000
```

## License, Attribution & Support

- **Weights:** {notice}
- **Code & Kernels:** Open-source under `AGPL-3.0-or-later` at [`Coolgrey6/dihedral-llm`](https://github.com/Coolgrey6/dihedral-llm). Commercial non-AGPL licenses & custom model/GPU benchmarking are available (`donniebugden75@gmail.com`).
- **Support Open-Source GPU Benchmarks:** Downloads are free. If these compressed weights or Triton kernels save your team GPU spend or electricity, you can fund future cloud A100/H100 benchmarks & open releases here: [Support & Receipts]({donate_url}) · [Direct Stripe Donation](https://donate.stripe.com/4gM14ofxP8xVf2a8pU1kA00)
"""
    (save_dir / "README.md").write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Turnkey 70B / 32B Production A100/H100 Benchmark & GPTQ Packing Suite.")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 3])
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 end-to-end (e.g. when GPU VRAM < model FP16 size)")
    parser.add_argument("--skip-micro", action="store_true")
    parser.add_argument("--save-dir", type=str, default="", help="Optional dir to save pre-packed e8p_{b}b_gptq bundles")
    parser.add_argument("--upload-repo", type=str, default="", help="Optional HF repo ID to upload saved bundles")
    parser.add_argument("--public", action="store_true", default=False)
    parser.add_argument("--donate-url", type=str, default="https://www.dihedralcore.com/llm/#support", help="Support/donation URL for the generated HF model card")
    parser.add_argument("--out", type=str, default="/workspace/pass6_production.json")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    per_gpu_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
    )
    total_vram_gb = per_gpu_vram_gb * max(n_gpus, 1)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 0

    cfg = AutoConfig.from_pretrained(args.model)
    hidden_size = int(cfg.hidden_size)
    intermediate_size = int(cfg.intermediate_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = hidden_size // n_heads
    n_layers = int(cfg.num_hidden_layers)
    # Estimate FP16 model size in GB cleanly to pick single-GPU vs device_map="auto" vs skip
    est_fp16_gb = (
        (n_layers * (2 * hidden_size * hidden_size + 2 * hidden_size * n_kv_heads * head_dim + 3 * hidden_size * intermediate_size)
         + 2 * int(cfg.vocab_size) * hidden_size) * 2.0 / (1024.0 ** 3)
    )

    print(
        f"=== Pass 6 Production Suite | {args.model} ({n_layers}L, H={hidden_size}, FFN={intermediate_size}, "
        f"GQA={n_heads}/{n_kv_heads}, est_fp16={est_fp16_gb:.1f} GB) | "
        f"{n_gpus}x {gpu_name} ({total_vram_gb:.1f} GB total, {sm_count} SMs/GPU, triton={triton_available()}) ===",
        flush=True,
    )

    payload: Dict[str, Any] = {
        "model": args.model,
        "gpu_name": gpu_name,
        "gpu_count": n_gpus,
        "per_gpu_vram_gb": round(per_gpu_vram_gb, 2),
        "total_vram_gb": round(total_vram_gb, 2),
        "sm_count": sm_count,
        "est_fp16_gb": round(est_fp16_gb, 2),
        "triton_available": bool(triton_available()),
        "bits": list(args.bits),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _flush_json() -> None:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.skip_micro:
        payload["layer_microbench"] = run_layer_microbench(
            device, hidden_size, intermediate_size, n_heads, n_kv_heads, bits_list=sorted(args.bits)
        )
        _flush_json()
        payload["kv_attn_gqa"] = run_kv_attn_bench(
            device, seq_lengths=(1024, 4096, 8192, 16384, 32768), h_q=n_heads, h_kv=n_kv_heads, head_dim=head_dim
        )
        _flush_json()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    calib_chunks = _load_wikitext_chunks(tok, "train", n_chunks=args.n_calib, seq_len=args.seq_len)
    eval_chunks = _load_wikitext_chunks(tok, "test", n_chunks=args.n_eval, seq_len=args.seq_len)

    print(f"\n## End-to-End Receipts ({args.model}, {n_gpus}x {gpu_name})")
    print("| Variant | GPUs | Batch | VRAM | WikiText-2 PPL | Throughput | Power | J/tok | Wh/1K |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")

    e2e_rows: List[Dict[str, Any]] = []
    payload["end_to_end"] = e2e_rows
    # 1) FP16 baseline (automatically spans 2x GPUs via device_map="auto" for 70B when needed!)
    if not args.skip_fp16 and total_vram_gb >= (est_fp16_gb + 4.0):
        _clear_cuda()
        if per_gpu_vram_gb >= (est_fp16_gb + 4.0):
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.float16, low_cpu_mem_usage=True
            ).to(device).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
            ).eval()
        e2e_rows.append(
            _measure_end_to_end(model, tok, "fp16", device, eval_chunks, args.batch_sizes, args.gen_tokens)
        )
        _flush_json()
        del model
        _clear_cuda()
    elif not args.skip_fp16:
        print(
            f"Skipping FP16 baseline (model needs ~{est_fp16_gb:.1f} GB VRAM; detected {total_vram_gb:.1f} GB total).",
            flush=True,
        )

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

    print(f"\nSaved complete production receipts to {out_path}", flush=True)

    if args.save_dir:
        save_root = Path(args.save_dir)
        save_root.mkdir(parents=True, exist_ok=True)
        # Copy the benchmark JSON receipt directly into save_dir so HF upload backs it up automatically!
        (save_root / out_path.name).write_text(out_path.read_text(encoding="utf-8"), encoding="utf-8")
        _write_hf_model_card(
            save_root,
            base_model=args.model,
            repo_id=args.upload_repo,
            bits_list=args.bits,
            e2e_rows=e2e_rows,
            gpu_name=gpu_name,
            donate_url=args.donate_url,
        )
        print(f"Wrote license-compliant model card + JSON receipt to {save_root}", flush=True)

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
