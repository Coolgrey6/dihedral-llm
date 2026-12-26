#!/usr/bin/env python3
"""Benchmark real bit-packed E8 Voronoi linear layers & GPU energy (VRAM, tok/s, J/tok).

Usage on Kaggle GPU (T4/P100/H100):
  python scripts/bench_e8_kernel.py --model Qwen/Qwen2.5-1.5B-Instruct --bits 3 4 --out e8_kernel_energy.json

Usage locally (single-layer shapes only, CPU/MPS):
  python scripts/bench_e8_kernel.py --layers-only --bits 2 3 4
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from dihedral_llm.quant import PackedE8Linear, pack_model_linear_weights, triton_available


class GPUPowerSampler:
    """Background GPU power sampler summing Watts across one or more CUDA devices."""

    def __init__(self, device_indices: Tuple[int, ...] = (0,), interval_s: float = 0.05) -> None:
        self.device_indices = tuple(device_indices)
        self.interval_s = interval_s
        self.samples_w: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml_handles: List[object] = []
        self._nvml = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml_handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.device_indices
            ]
            self._nvml = pynvml
        except Exception:
            self._nvml = None

    def _read_watts(self) -> Optional[float]:
        if self._nvml is not None and self._nvml_handles:
            try:
                return sum(
                    float(self._nvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
                    for h in self._nvml_handles
                )
            except Exception:
                return None
        try:
            total = 0.0
            for idx in self.device_indices:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={idx}",
                        "--query-gpu=power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.0,
                ).strip()
                total += float(out)
            return total
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            w = self._read_watts()
            if w is not None:
                self.samples_w.append(w)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples_w.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples_w:
            return None
        return sum(self.samples_w) / len(self.samples_w)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench_single_layers(
    shapes: List[Tuple[int, int]],
    bits_list: List[int],
    device: torch.device,
    group_size: int = 64,
    codec: str = "e8p",
    batch_sizes: Sequence[int] = (1,),
    warmup: int = 10,
    iters: int = 50,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32

    for batch_m in batch_sizes:
        print(
            f"\n## Single-Layer Decode Benchmark (M={batch_m}, codec={codec}, "
            f"device={device}, triton={triton_available()})"
        )
        print("| Shape (N×K) | M | Format | Weight MB | Ratio | Latency ms | Eff. BW (GB/s) | Speedup |")
        print("|---|---:|---|---:|---:|---:|---:|---:|")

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
            print(
                f"| {n}×{k} | {batch_m} | fp16 | {fp16_bytes/1048576:.2f} | 1.00× | "
                f"{fp16_ms:.3f} | {fp16_bw:.1f} | 1.00× |"
            )
            results.append(
                {
                    "shape": f"{n}x{k}",
                    "batch_m": int(batch_m),
                    "format": "fp16",
                    "weight_mb": round(fp16_bytes / 1048576.0, 2),
                    "compression_ratio": 1.0,
                    "latency_ms": round(fp16_ms, 4),
                    "effective_bw_gbs": round(fp16_bw, 2),
                    "speedup_vs_fp16": 1.0,
                }
            )

            for b in bits_list:
                plin = PackedE8Linear.from_linear(
                    lin, bits=b, group_size=group_size, refine_scale=False, codec=codec
                )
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
                speedup = fp16_ms / ms
                print(
                    f"| {n}×{k} | {batch_m} | e8_{b}b | {w_bytes/1048576:.2f} | {ratio:.2f}× | "
                    f"{ms:.3f} | {bw:.1f} | {speedup:.2f}× |"
                )
                results.append(
                    {
                        "shape": f"{n}x{k}",
                        "batch_m": int(batch_m),
                        "format": f"e8_{b}b",
                        "weight_mb": round(w_bytes / 1048576.0, 2),
                        "compression_ratio": round(ratio, 3),
                        "latency_ms": round(ms, 4),
                        "effective_bw_gbs": round(bw, 2),
                        "speedup_vs_fp16": round(speedup, 3),
                    }
                )
    return results


def _active_cuda_indices(model: nn.Module) -> Tuple[int, ...]:
    idxs = set()
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_cuda:
            idxs.add(t.device.index if t.device.index is not None else 0)
    return tuple(sorted(idxs)) if idxs else (0,)


def bench_model_energy(
    model_name: str,
    bits_list: List[int],
    device: torch.device,
    group_size: int = 64,
    codec: str = "e8p",
    gen_tokens: int = 128,
    runs: int = 3,
    device_map: str = "auto",
    refine_scale: bool = False,
) -> List[Dict[str, object]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    results: List[Dict[str, object]] = []
    prompt = "Explain why optimal sphere packing in 8 dimensions reduces rounding error in neural networks."
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_auto_fp16 = (
        device.type == "cuda"
        and device_map == "auto"
        and torch.cuda.device_count() > 1
    )

    print(f"\n## End-to-End Model VRAM, Throughput & GPU Energy ({model_name}, codec={codec})")
    print("| Format | GPUs | VRAM Alloc (MB) | Peak VRAM (MB) | tok/s | Total Power (W) | J/token | Wh/1K tok |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    for mode in ["fp16"] + [f"e8_{b}b" for b in bits_list]:
        gc.collect()
        if device.type == "cuda":
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

        pack_stats: Dict[str, float] = {}
        if mode == "fp16":
            if use_auto_fp16:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
                ).eval()
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.float16
                ).to(device).eval()
        else:
            bits = int(mode.split("_")[1].rstrip("b"))
            if device.type == "cuda":
                # Stream-pack layer-by-layer onto GPU 0 so even 8B models fit on ONE single T4!
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.float16, low_cpu_mem_usage=True
                ).eval()
                pack_stats = pack_model_linear_weights(
                    model,
                    bits=bits,
                    group_size=group_size,
                    refine_scale=refine_scale,
                    codec=codec,
                    target_device=torch.device("cuda:0"),
                    verbose=True,
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name, dtype=torch.float16
                ).to(device).eval()
                pack_stats = pack_model_linear_weights(
                    model,
                    bits=bits,
                    group_size=group_size,
                    refine_scale=refine_scale,
                    codec=codec,
                    verbose=True,
                )

        input_dev = next(model.parameters()).device
        inp = tok(prompt, return_tensors="pt").to(input_dev)
        active_gpus = _active_cuda_indices(model) if device.type == "cuda" else ()
        n_gpus = len(active_gpus) if device.type == "cuda" else 0

        if device.type == "cuda":
            alloc_mb = sum(torch.cuda.memory_allocated(i) for i in active_gpus) / 1048576.0
            for i in active_gpus:
                torch.cuda.reset_peak_memory_stats(i)
        else:
            alloc_mb = sum(
                t.numel() * t.element_size()
                for t in list(model.parameters()) + list(model.buffers())
            ) / 1048576.0

        # Warmup generation
        with torch.no_grad():
            _ = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        _sync(device)

        sampler = GPUPowerSampler(device_indices=active_gpus) if device.type == "cuda" else None
        if sampler is not None:
            sampler.start()
        t0 = time.perf_counter()
        total_new = 0
        sample_text = ""
        with torch.no_grad():
            for run_idx in range(runs):
                out = model.generate(
                    **inp,
                    min_new_tokens=gen_tokens,
                    max_new_tokens=gen_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
                total_new += out.shape[1] - inp["input_ids"].shape[1]
                if run_idx == 0:
                    sample_text = tok.decode(
                        out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True
                    ).replace("\n", " ")[:140]
        _sync(device)
        elapsed_s = time.perf_counter() - t0
        avg_w = sampler.stop() if sampler is not None else None
        peak_mb = (
            sum(torch.cuda.max_memory_allocated(i) for i in active_gpus) / 1048576.0
            if device.type == "cuda"
            else alloc_mb
        )
        tok_s = total_new / max(elapsed_s, 1e-6)
        j_tok = (avg_w / tok_s) if (avg_w is not None and tok_s > 0) else None
        wh_1k = (j_tok * 1000.0 / 3600.0) if j_tok is not None else None

        w_str = f"{avg_w:.1f}" if avg_w is not None else "n/a"
        j_str = f"{j_tok:.3f}" if j_tok is not None else "n/a"
        wh_str = f"{wh_1k:.3f}" if wh_1k is not None else "n/a"
        print(
            f"| {mode} | {n_gpus} | {alloc_mb:.1f} | {peak_mb:.1f} | {tok_s:.1f} | "
            f"{w_str} | {j_str} | {wh_str} |",
            flush=True,
        )
        if sample_text:
            print(f"  sample[{mode}]: {sample_text}", flush=True)
        results.append(
            {
                "format": mode,
                "n_gpus": n_gpus,
                "active_gpus": list(active_gpus),
                "pack_stats": pack_stats,
                "vram_alloc_mb": round(alloc_mb, 2),
                "vram_peak_mb": round(peak_mb, 2),
                "tokens_per_sec": round(tok_s, 2),
                "avg_gpu_watts": round(avg_w, 2) if avg_w is not None else None,
                "joules_per_token": round(j_tok, 4) if j_tok is not None else None,
                "wh_per_1k_tokens": round(wh_1k, 4) if wh_1k is not None else None,
                "gen_tokens_total": total_new,
                "elapsed_sec": round(elapsed_s, 3),
                "sample_text": sample_text,
            }
        )
        del model
        gc.collect()
        if device.type == "cuda":
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark packed E8 Voronoi kernels & GPU energy.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--codec", type=str, choices=["e8p", "voronoi"], default="e8p")
    parser.add_argument("--device-map", type=str, choices=["auto", "single"], default="auto")
    parser.add_argument("--refine-scale", action="store_true",
                        help="Enable 3-point MSE scale refinement during packing (slower)")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--gen-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1],
                        help="Decode batch sizes M to benchmark for single-layer kernels (e.g. 1 4 8 16 32)")
    parser.add_argument("--layers-only", action="store_true")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload: Dict[str, object] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "triton_available": triton_available(),
        "codec": args.codec,
        "bits": args.bits,
        "group_size": args.group_size,
        "layers": bench_single_layers(
            [(256, 1536), (4096, 4096), (4096, 14336), (11008, 4096), (14336, 4096)],
            args.bits,
            device,
            args.group_size,
            codec=args.codec,
            batch_sizes=args.batch_sizes,
        ),
    }
    if not args.layers_only:
        payload["model"] = args.model
        payload["end_to_end"] = bench_model_energy(
            args.model,
            args.bits,
            device,
            args.group_size,
            codec=args.codec,
            gen_tokens=args.gen_tokens,
            runs=args.runs,
            device_map=args.device_map,
            refine_scale=args.refine_scale,
        )

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
