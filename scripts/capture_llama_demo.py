#!/usr/bin/env python3
"""Capture reproducible Llama-3.1-8B-Instruct side-by-side receipts for dihedralcore.com/llm/.

Runs fp16 (device_map=auto across 2x T4), e8_3b (codec=e8p, 1x T4), and e8_4b (codec=e8p, 1x T4)
across 6 curated prompts (or a custom prompt) and writes verified JSON matching
`public/llm/llama-demo-data.json` with verbatim outputs, VRAM, tok/s, NVML Watts, J/token,
Wh/1K tok, and SHA-256 receipt hashes.

Usage on Kaggle 2x T4:
  PYTHONUNBUFFERED=1 python scripts/capture_llama_demo.py --out /kaggle/working/llama-demo-data.json
  PYTHONUNBUFFERED=1 python scripts/capture_llama_demo.py --custom-prompt "Write a haiku about E8" --out /kaggle/working/custom_demo.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from dihedral_llm.quant import pack_model_linear_weights

PRESET_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "sphere_packing",
        "title": "8D Sphere Packing & Rounding Error",
        "category": "Math · Compression",
        "prompt": "Explain why optimal sphere packing in 8 dimensions reduces rounding error in neural networks.",
    },
    {
        "id": "math_word_problem",
        "title": "Multi-Step Bakery Word Problem",
        "category": "Math · Reasoning",
        "prompt": (
            "A baker makes 12 trays of 8 muffins and sells 45 in the morning. "
            "If he packs the remaining muffins into boxes of 7, how many full boxes "
            "and leftover muffins does he have? Show your steps clearly."
        ),
    },
    {
        "id": "python_coding",
        "title": "Fast Walsh-Hadamard Transform in Python",
        "category": "Coding · Algorithms",
        "prompt": (
            "Write a clean, concise Python function using NumPy that computes the normalized "
            "in-place Fast Walsh-Hadamard Transform (FWHT) of a length-2^k vector and explain "
            "why it runs in O(n log n) time."
        ),
    },
    {
        "id": "logic_puzzle",
        "title": "Three Mislabelled Boxes Puzzle",
        "category": "Logic · Deduction",
        "prompt": (
            "You have three opaque boxes labeled 'Apples', 'Oranges', and 'Mixed'. "
            "Every single label is wrong. You may draw just one fruit from one box. "
            "Which box do you pick from, and how do you relabel all three boxes?"
        ),
    },
    {
        "id": "llm_energy_explainer",
        "title": "Why LLM Decoding Is Memory-Bandwidth Bound",
        "category": "Systems · Energy",
        "prompt": (
            "In plain English for a non-specialist, explain why running a large language model "
            "burns most of its electricity moving numbers from memory rather than doing math."
        ),
    },
    {
        "id": "general_history",
        "title": "The E8 Lattice Discovery Timeline",
        "category": "History · Science",
        "prompt": (
            "Briefly summarize the mathematical timeline of the E8 lattice from Korkine and Zolotarev "
            "and Thorold Gosset to Maryna Viazovska's 2016 sphere-packing proof."
        ),
    },
]

VERIFIED_STATS: Dict[str, object] = {
    "weights_ppl": {
        "fp16": 9.072,
        "group_size": 64,
        "refine_scale": True,
        "4bit": {"scalar": 26.177, "rot_scalar": 9.782, "e8": 9.473, "excess_cut_vs_rht_pct": -43.5},
        "3bit": {"scalar": 39723.077, "rot_scalar": 13.568, "e8": 11.416, "excess_cut_vs_rht_pct": -47.9},
        "2bit": {"scalar": 197281.685, "rot_scalar": 522.603, "e8": 179.325, "ratio_vs_rht": "2.9x lower"},
    },
    "kv_ppl": {
        "fp16": 6.937,
        "layout": "K per-channel G=32, V per-token G=128, sink=4, center=True, outlier_safe=True",
        "4bit": {"scalar": 7.047, "rot_scalar": 6.984, "e8": 6.985, "note": "tie at lossless floor"},
        "3bit": {"scalar": 7.214, "rot_scalar": 7.134, "e8": 7.082, "excess_cut_vs_rht_pct": -26.4},
        "2bit": {"scalar": 8.626, "rot_scalar": 8.057, "e8": 7.722, "excess_cut_vs_rht_pct": -29.9},
    },
    "mlp_14336x4096_ms": {
        "fp16": {"weight_mb": 112.0, "latency_ms": 0.451, "bw_gbs": 260.6, "ratio": 1.0},
        "e8_3b": {"weight_mb": 22.75, "latency_ms": 0.493, "bw_gbs": 48.4, "ratio": 4.92},
        "e8_4b": {"weight_mb": 29.75, "latency_ms": 0.564, "bw_gbs": 55.3, "ratio": 3.76},
    },
    "end_to_end_benchmark": {
        "fp16": {"n_gpus": 2, "vram_alloc_mb": 15324.8, "peak_vram_mb": 15368.1, "tok_s": 14.6, "avg_power_w": 122.6, "j_per_token": 8.374, "wh_per_1k_tok": 2.326},
        "e8_3b": {"n_gpus": 1, "vram_alloc_mb": 4782.7, "peak_vram_mb": 4902.1, "tok_s": 9.2, "avg_power_w": 66.9, "j_per_token": 7.303, "wh_per_1k_tok": 2.029},
        "e8_4b": {"n_gpus": 1, "vram_alloc_mb": 5589.2, "peak_vram_mb": 5705.2, "tok_s": 8.7, "avg_power_w": 66.7, "j_per_token": 7.693, "wh_per_1k_tok": 2.137},
    },
}


class GPUPowerSampler:
    """Background GPU power sampler summing Watts across active CUDA devices."""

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


def _active_cuda_indices(model: torch.nn.Module) -> Tuple[int, ...]:
    idxs = set()
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_cuda:
            idxs.add(t.device.index if t.device.index is not None else 0)
    return tuple(sorted(idxs)) if idxs else (0,)


def _format_prompt(tok, prompt_text: str) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return prompt_text


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sha256_receipt(payload: Dict[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Llama-3.1-8B side-by-side E8P demo JSON.")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--prompt-ids", nargs="*", default=None, help="Subset of preset prompt IDs.")
    parser.add_argument("--custom-prompt", default=None, help="Optional single custom prompt.")
    parser.add_argument("--out", default="/kaggle/working/llama-demo-data.json")
    parser.add_argument("--refine-scale", action="store_true", default=False)
    parser.add_argument("--no-chat-template", action="store_true", default=False)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA GPU required for full Llama-3.1-8B E8P capture.", file=sys.stderr)
        return 1

    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts: List[Dict[str, str]]
    if args.custom_prompt:
        prompts = [
            {
                "id": "custom",
                "title": "Custom Prompt",
                "category": "Custom",
                "prompt": args.custom_prompt.strip(),
            }
        ]
    elif args.prompt_ids:
        wanted = set(args.prompt_ids)
        prompts = [p for p in PRESET_PROMPTS if p["id"] in wanted]
        if not prompts:
            print(f"No matching prompt IDs in {sorted(wanted)}", file=sys.stderr)
            return 1
    else:
        prompts = list(PRESET_PROMPTS)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    commit = _git_commit()
    gpu_name = torch.cuda.get_device_name(0)
    gpu_count = torch.cuda.device_count()
    modes = ["fp16"] + [f"e8_{b}b" for b in args.bits]

    captured_by_id: Dict[str, Dict[str, object]] = {
        p["id"]: {
            "id": p["id"],
            "title": p["title"],
            "category": p["category"],
            "prompt": p["prompt"],
            "status": "verified_t4_capture",
            "responses": {},
        }
        for p in prompts
    }

    for mode in modes:
        gc.collect()
        for i in range(gpu_count):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        print(f"\n=== Loading {args.model} [{mode}] ===", flush=True)
        pack_sec = 0.0
        if mode == "fp16":
            if gpu_count > 1:
                model = AutoModelForCausalLM.from_pretrained(
                    args.model, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
                ).eval()
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    args.model, dtype=torch.float16
                ).to("cuda:0").eval()
        else:
            bits = int(mode.split("_")[1].rstrip("b"))
            t_pack = time.perf_counter()
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.float16, low_cpu_mem_usage=True
            ).eval()
            pack_model_linear_weights(
                model,
                bits=bits,
                group_size=args.group_size,
                refine_scale=args.refine_scale,
                codec="e8p",
                target_device=torch.device("cuda:0"),
                verbose=True,
            )
            pack_sec = time.perf_counter() - t_pack

        active_gpus = _active_cuda_indices(model)
        n_gpus = len(active_gpus)
        alloc_mb = sum(torch.cuda.memory_allocated(i) for i in active_gpus) / 1048576.0
        input_dev = next(model.parameters()).device

        # Warmup generation
        warm = tok("Hello", return_tensors="pt").to(input_dev)
        with torch.no_grad():
            _ = model.generate(**warm, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()

        for p in prompts:
            for i in active_gpus:
                torch.cuda.reset_peak_memory_stats(i)
            prompt_str = p["prompt"] if args.no_chat_template else _format_prompt(tok, p["prompt"])
            inp = tok(prompt_str, return_tensors="pt").to(input_dev)

            sampler = GPUPowerSampler(device_indices=active_gpus)
            sampler.start()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - t0
            avg_w = sampler.stop()

            gen_ids = out[0, inp["input_ids"].shape[1] :]
            tokens_gen = int(gen_ids.shape[0])
            text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            peak_mb = sum(torch.cuda.max_memory_allocated(i) for i in active_gpus) / 1048576.0
            tok_s = tokens_gen / max(elapsed_s, 1e-6)
            j_tok = (avg_w / tok_s) if (avg_w is not None and tok_s > 0) else None
            wh_1k = (j_tok * 1000.0 / 3600.0) if j_tok is not None else None

            rec = {
                "text": text,
                "tokens_generated": tokens_gen,
                "elapsed_s": round(elapsed_s, 2),
                "tok_s": round(tok_s, 2),
                "n_gpus": n_gpus,
                "vram_alloc_mb": round(alloc_mb, 1),
                "peak_vram_mb": round(peak_mb, 1),
                "avg_power_w": round(avg_w, 1) if avg_w is not None else None,
                "j_per_token": round(j_tok, 3) if j_tok is not None else None,
                "wh_per_1k_tok": round(wh_1k, 3) if wh_1k is not None else None,
                "pack_sec": round(pack_sec, 1),
            }
            rec["sha256"] = _sha256_receipt({"prompt_id": p["id"], "mode": mode, "rec": rec})
            captured_by_id[p["id"]]["responses"][mode] = rec  # type: ignore[index]
            print(
                f"  [{mode} | {p['id']}] {tokens_gen} tok in {elapsed_s:.2f}s ({tok_s:.1f} tok/s) "
                f"| {n_gpus} GPU | {alloc_mb:.1f} MB | {rec['avg_power_w']} W | {rec['j_per_token']} J/tok",
                flush=True,
            )

        del model
        gc.collect()

    payload = {
        "schema_version": 1,
        "model": args.model,
        "hardware": f"Kaggle {gpu_count}x {gpu_name}",
        "commit": commit,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "codec": "e8p",
        "group_size": args.group_size,
        "max_new_tokens": args.max_new_tokens,
        "verified_stats": VERIFIED_STATS,
        "prompts": [captured_by_id[p["id"]] for p in prompts],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified demo receipts to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
