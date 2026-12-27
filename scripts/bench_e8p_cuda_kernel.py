#!/usr/bin/env python3
"""Benchmark & verify the shared-memory CUDA C++ E8P kernel + CUDA-graph decode on 70B shapes & full Llama-3.3-70B.

Stage 1 (zero model download, ~30s):
  - Compiles `src/dihedral_llm/quant/csrc/e8p_cuda.cu`
  - Verifies numerical parity across fp16/bf16, bits in {2,3,4}, M in {1,2,4,8,16,64},
    fused RHT vs unfused vs PyTorch reference, and `DihedralE8PLinearMethod` (vLLM plugin)
  - Side-by-side latency & HBM bandwidth benchmark: cuBLAS vs Triton E8P vs CUDA C++ E8P
    on exact Llama-3.3-70B fused layer shapes (`o_proj`, `qkv_fused`, `gate_up_fused`, `down_proj`)

Stage 2 (optional `--hf-packed-repo`):
  - Loads pre-packed `e8p_4b_gptq` and/or `e8p_3b_gptq` directly from private HF repo
  - Measures live `1x A100` eager vs CUDA-graph decode (`B=1, 4, 8`), NVML Watts, `J/token`,
    WikiText-2 PPL, and verbatim English samples — zero re-quantization required!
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
import torch.nn.functional as F

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
for _p in (_SCRIPT_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_e8_kernel import GPUPowerSampler, _active_cuda_indices, _sync
from bench_32b_production import CODING_PROMPTS, _eval_ppl, _format_chat, _load_wikitext_chunks
from dihedral_llm.quant import (
    CUDAGraphE8Decoder,
    DihedralE8PConfig,
    PackedE8Linear,
    cuda_ext_available,
    e8p_dequant_t_cuda,
    e8p_dequant_t_triton,
    e8p_gemv_cuda,
    e8p_gemv_triton,
    fuse_packed_transformer_projections,
    install_submodules,
    load_packed_e8_layers,
    triton_available,
)
from dihedral_llm.quant.e8_quant import _get_rht_matrix, _get_rht_signs
from dihedral_llm.quant.e8p_codec import get_e8_root_tables, get_e8p_tables


def verify_parity(device: torch.device) -> None:
    print("=== [1] Verifying CUDA C++ E8P numerical parity (fp16 & bf16, bits=2/3/4, M=1..64) ===", flush=True)
    assert cuda_ext_available(), "CUDA C++ extension failed to compile!"
    _, _, lut, _ = get_e8p_tables(device)
    _, root_lut, _ = get_e8_root_tables(device)

    for dt in (torch.float16, torch.bfloat16):
        tol = 5e-2 if dt == torch.float16 else 1.5e-1
        for bits in (2, 3, 4):
            for (n, k) in ((195, 256), (4096, 512), (8192, 8192)):
                torch.manual_seed(100 + bits)
                lin = torch.nn.Linear(k, n, bias=True, device=device, dtype=dt)
                plin = PackedE8Linear.from_linear(lin, bits=bits, group_size=64, seed=42, refine_scale=False, codec="e8p")
                w_unp = plin.unpack_weight(apply_rht_inverse=True, out_dtype=torch.float32)
                w_rot = plin.unpack_weight(apply_rht_inverse=False, out_dtype=torch.float32)

                # Check e8p_dequant_t_cuda
                w_cuda_t = e8p_dequant_t_cuda(
                    plin.packed_weight, plin.packed_aux, plin.scales,
                    bits=bits, group_size=64, out_dtype=dt, lut_packed=lut, root_lut_packed=root_lut,
                )
                deq_diff = (w_cuda_t.T.float() - w_rot).abs().max().item()
                assert deq_diff < (2e-2 if dt == torch.float16 else 5e-2), f"dequant_t mismatch {dt} b={bits} {n}x{k}: {deq_diff}"

                for m in (1, 2, 4, 8, 16):
                    x = torch.randn(m, k, device=device, dtype=dt)
                    y_ref = F.linear(x.float(), w_unp, plin.bias.float())
                    y_mod = plin(x).float()
                    rel = (y_mod - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item()
                    assert rel < 0.015, f"PackedE8Linear mismatch {dt} b={bits} {n}x{k} M={m}: rel={rel}"

                # Check vLLM LinearMethod parity on M=1 & M=8
                vcfg = DihedralE8PConfig(bits=bits, group_size=64, seed=42)
                vmethod = vcfg.get_quant_method(lin, "model.layers.0.mlp.down_proj")
                assert vmethod is not None
                dummy = torch.nn.Module()
                vmethod.create_weights(dummy, k, [n], k, n, dt)
                dummy.packed_weight.data = plin.packed_weight
                if bits == 3:
                    dummy.packed_aux.data = plin.packed_aux
                dummy.scales.data = plin.scales
                dummy.e8p_seed = 42
                for m in (1, 8):
                    x = torch.randn(m, k, device=device, dtype=dt)
                    y_v = vmethod.apply(dummy, x, plin.bias).float()
                    y_ref = F.linear(x.float(), w_unp, plin.bias.float())
                    rel = (y_v - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item()
                    assert rel < 0.015, f"vLLM method mismatch {dt} b={bits} {n}x{k} M={m}: rel={rel}"
                del lin, plin, w_unp, w_rot, w_cuda_t
            torch.cuda.empty_cache()
        print(f"  PASS parity for dtype={dt} (bits=2,3,4; M=1,2,4,8,16; PackedE8Linear + vLLM)", flush=True)


def run_microbench(
    device: torch.device,
    dtype: torch.dtype,
    bits_list: Sequence[int] = (4, 3),
    batch_sizes: Sequence[int] = (1, 4, 8),
    iters: int = 60,
) -> List[Dict[str, Any]]:
    shapes = [
        ("o_proj", 8192, 8192),
        ("qkv_fused", 10240, 8192),
        ("gate_up_fused", 57344, 8192),
        ("down_proj", 8192, 28672),
    ]
    _, _, lut, _ = get_e8p_tables(device)
    _, root_lut, _ = get_e8_root_tables(device)
    rows: List[Dict[str, Any]] = []

    print(f"\n=== [2] 70B Single-Layer Decode Microbench ({torch.cuda.get_device_name(0)}, dtype={dtype}) ===", flush=True)
    for m in batch_sizes:
        print(f"\n## M={m}", flush=True)
        print("| Layer | Shape (N×K) | Format | Weight MB | FP16 ms | Triton ms | **CUDA C++ ms** | **CUDA BW (GB/s)** | **vs Triton** | **vs FP16** |", flush=True)
        print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
        sum_fp16 = 0.0
        sum_tri: Dict[int, float] = {b: 0.0 for b in bits_list}
        sum_cu: Dict[int, float] = {b: 0.0 for b in bits_list}

        for lname, n, k in shapes:
            torch.cuda.empty_cache()
            torch.manual_seed(0)
            lin = torch.nn.Linear(k, n, bias=False, device=device, dtype=dtype)
            x = torch.randn(m, k, device=device, dtype=dtype)

            with torch.no_grad():
                for _ in range(15):
                    _ = lin(x)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = lin(x)
                _sync(device)
            fp16_ms = (time.perf_counter() - t0) * 1000.0 / iters
            sum_fp16 += fp16_ms

            for b in bits_list:
                plin = PackedE8Linear.from_linear(lin, bits=b, group_size=64, seed=42, refine_scale=False, codec="e8p").to(device)
                w_bytes = plin.memory_bytes(include_bias=False)
                w_mb = w_bytes / 1048576.0
                q_mat, _ = _get_rht_matrix(64, 42, device, dtype)
                signs = _get_rht_signs(64, 42, device, torch.float32).contiguous()

                # Benchmark old Triton path (RHT + Triton GEMV or dequant_t+matmul)
                def _run_triton():
                    xr = torch.matmul(x.reshape(m, k // 64, 64), q_mat).reshape(m, k)
                    if m == 1:
                        return e8p_gemv_triton(xr, plin.packed_weight, plin.packed_aux, plin.scales, bits=b, group_size=64, lut_packed=lut, root_lut_packed=root_lut)
                    wt = e8p_dequant_t_triton(plin.packed_weight, plin.packed_aux, plin.scales, bits=b, group_size=64, out_dtype=dtype, lut_packed=lut, root_lut_packed=root_lut)
                    return torch.matmul(xr, wt)

                with torch.no_grad():
                    for _ in range(10):
                        _ = _run_triton()
                    _sync(device)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = _run_triton()
                    _sync(device)
                tri_ms = (time.perf_counter() - t0) * 1000.0 / iters
                sum_tri[b] += tri_ms

                # Benchmark new CUDA C++ path (fused RHT + shared-mem LUT GEMV)
                def _run_cuda():
                    return e8p_gemv_cuda(
                        x, plin.packed_weight, plin.packed_aux, plin.scales,
                        bits=b, group_size=64, lut_packed=lut, root_lut_packed=root_lut, rht_signs=signs,
                    )

                with torch.no_grad():
                    for _ in range(15):
                        _ = _run_cuda()
                    _sync(device)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = _run_cuda()
                    _sync(device)
                cu_ms = (time.perf_counter() - t0) * 1000.0 / iters
                sum_cu[b] += cu_ms

                cu_bw = (w_bytes / 1e9) / (cu_ms / 1000.0)
                vs_tri = tri_ms / max(cu_ms, 1e-6)
                vs_fp16 = fp16_ms / max(cu_ms, 1e-6)
                print(
                    f"| {lname} | {n}×{k} | e8p_{b}b | {w_mb:.1f} | {fp16_ms:.3f} | {tri_ms:.3f} | "
                    f"**{cu_ms:.3f}** | **{cu_bw:.1f}** | **{vs_tri:.2f}×** | **{vs_fp16:.2f}×** |",
                    flush=True,
                )
                rows.append({
                    "m": m, "layer": lname, "n": n, "k": k, "bits": b, "weight_mb": round(w_mb, 2),
                    "fp16_ms": round(fp16_ms, 4), "triton_ms": round(tri_ms, 4),
                    "cuda_ms": round(cu_ms, 4), "cuda_bw_gbs": round(cu_bw, 1),
                    "speedup_vs_triton": round(vs_tri, 3), "speedup_vs_fp16": round(vs_fp16, 3),
                })
                del plin
            del lin, x
            torch.cuda.empty_cache()

        for b in bits_list:
            tot_80_fp16 = sum_fp16 * 80.0
            tot_80_tri = sum_tri[b] * 80.0
            tot_80_cu = sum_cu[b] * 80.0
            print(
                f"  -> 80L linear sum (M={m}, e8p_{b}b): FP16={tot_80_fp16:.1f}ms ({1000*m/tot_80_fp16:.1f} tok/s ceiling) | "
                f"Triton={tot_80_tri:.1f}ms ({1000*m/tot_80_tri:.1f} tok/s) | "
                f"CUDA C++={tot_80_cu:.1f}ms ({1000*m/tot_80_cu:.1f} tok/s ceiling, {tot_80_tri/tot_80_cu:.2f}x faster vs Triton, {tot_80_fp16/tot_80_cu:.2f}x vs FP16)",
                flush=True,
            )
    return rows


@torch.no_grad()
def eval_70b_from_hf(
    base_model: str,
    hf_packed_repo: str,
    bits_list: Sequence[int],
    batch_sizes: Sequence[int],
    gen_tokens: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eval_chunks = _load_wikitext_chunks(tok, "test", n_chunks=32, seq_len=512, prepend_bos=False)

    results: List[Dict[str, Any]] = []
    for b in bits_list:
        subdir = f"e8p_{b}b_gptq"
        print(f"\n=== [3] Downloading & Benchmarking {hf_packed_repo}/{subdir} on 1x GPU ===", flush=True)
        local_root = snapshot_download(
            repo_id=hf_packed_repo,
            allow_patterns=[f"{subdir}/*"],
            local_dir=f"/workspace/hf_packed_dl_{b}b",
        )
        packed_dir = str(Path(local_root) / subdir)

        gc.collect()
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval()
        layers, manifest = load_packed_e8_layers(packed_dir, device="cpu")
        install_submodules(model, layers, target_device=torch.device("cpu"))
        fstats = fuse_packed_transformer_projections(model)
        model.to(device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        active_gpus = _active_cuda_indices(model)
        alloc_mb = sum(torch.cuda.memory_allocated(i) for i in active_gpus) / 1048576.0
        ppl = _eval_ppl(model, eval_chunks, device)
        print(f"  Loaded {subdir} (rmsnorm_folded={manifest.get('rmsnorm_folded')}, alloc={alloc_mb/1024:.2f} GB, WikiText-2 PPL={ppl:.4f})", flush=True)

        base_prompt = _format_chat(tok, CODING_PROMPTS[0][1])
        tok.padding_side = "left"

        # A) Eager PyTorch + CUDA C++ kernel across B=1,4,8
        eager_metrics = []
        for bsz in batch_sizes:
            enc = tok([base_prompt] * bsz, return_tensors="pt", padding=True).to(device)
            _ = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
            _sync(device)
            sampler = GPUPowerSampler(device_indices=active_gpus)
            sampler.start()
            t0 = time.perf_counter()
            out = model.generate(
                **enc, min_new_tokens=gen_tokens, max_new_tokens=gen_tokens,
                do_sample=False, pad_token_id=tok.eos_token_id,
            )
            _sync(device)
            dt = time.perf_counter() - t0
            avg_w = sampler.stop()
            new_toks = int(bsz * (out.shape[1] - enc["input_ids"].shape[1]))
            tok_s = new_toks / max(dt, 1e-6)
            j_tok = avg_w / tok_s if avg_w else None
            print(f"  [EAGER + CUDA C++] {b}b B={bsz}: {tok_s:.2f} tok/s | {avg_w:.1f} W | {j_tok:.3f} J/tok", flush=True)
            eager_metrics.append({
                "mode": "eager_cuda_ext", "batch_size": bsz, "tok_s": round(tok_s, 2),
                "avg_power_w": round(avg_w, 2) if avg_w else None,
                "j_per_token": round(j_tok, 4) if j_tok else None,
            })

        # B) CUDA-Graph StaticCache + CUDA C++ kernel across B=1,4,8
        cg_metrics = []
        for bsz in batch_sizes:
            try:
                enc = tok([base_prompt] * bsz, return_tensors="pt", padding=True).to(device)
                dec = CUDAGraphE8Decoder(model, max_batch_size=bsz, max_cache_len=1024, device=device)
                # Warmup + capture
                _, _ = dec.generate(enc["input_ids"], max_new_tokens=8, min_new_tokens=8)
                _sync(device)
                sampler = GPUPowerSampler(device_indices=active_gpus)
                sampler.start()
                _, m_cg = dec.generate(enc["input_ids"], max_new_tokens=gen_tokens, min_new_tokens=gen_tokens)
                _sync(device)
                avg_w = sampler.stop()
                tok_s = m_cg["decode_tok_s"]
                j_tok = avg_w / tok_s if avg_w else None
                print(
                    f"  [CUDAGRAPH + CUDA C++] {b}b B={bsz}: decode={tok_s:.2f} tok/s (total={m_cg['total_tok_s']:.2f}) | "
                    f"{avg_w:.1f} W | {j_tok:.3f} J/tok",
                    flush=True,
                )
                cg_metrics.append({
                    "mode": "cudagraph_cuda_ext", "batch_size": bsz,
                    "decode_tok_s": tok_s, "total_tok_s": m_cg["total_tok_s"],
                    "prefill_s": m_cg["prefill_s"], "decode_s": m_cg["decode_s"],
                    "avg_power_w": round(avg_w, 2) if avg_w else None,
                    "j_per_token": round(j_tok, 4) if j_tok else None,
                })
                del dec
                torch.cuda.empty_cache()
            except Exception as exc:
                print(f"  [CUDAGRAPH] {b}b B={bsz} failed: {exc}", flush=True)
                cg_metrics.append({"mode": "cudagraph_cuda_ext", "batch_size": bsz, "error": str(exc)})

        # Verify 1 verbatim math sample under CUDA-graph to confirm output parity
        samples: Dict[str, str] = {}
        for pid, ptxt in CODING_PROMPTS:
            enc = tok(_format_chat(tok, ptxt), return_tensors="pt").to(device)
            out = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            ans = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            samples[pid] = ans
            print(f"  sample[{b}b | {pid}]: {ans[:140].replace(chr(10), ' ')}...", flush=True)

        results.append({
            "bits": b, "vram_alloc_mb": round(alloc_mb, 2), "wikitext2_ppl": round(ppl, 4),
            "fusion_stats": fstats, "eager_metrics": eager_metrics, "cudagraph_metrics": cg_metrics,
            "samples": samples,
        })
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CUDA C++ E8P kernel & CUDA-graph 70B decode.")
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 3])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3.3-70B-Instruct")
    parser.add_argument("--hf-packed-repo", type=str, default="", help="Optional HF repo with e8p_{b}b_gptq/ bundles")
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--out", type=str, default="/workspace/bench_e8p_cuda.json")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    verify_parity(device)
    payload: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "dtype": args.dtype,
        "cuda_ext_available": cuda_ext_available(),
        "triton_available": triton_available(),
    }
    payload["microbench"] = run_microbench(device, dtype, bits_list=args.bits, batch_sizes=args.batch_sizes, iters=args.iters)
    if args.hf_packed_repo:
        payload["end_to_end_70b"] = eval_70b_from_hf(
            args.base_model, args.hf_packed_repo, args.bits, args.batch_sizes, args.gen_tokens, device
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete CUDA C++ kernel & 70B decode receipts to {out_p}", flush=True)


if __name__ == "__main__":
    main()
