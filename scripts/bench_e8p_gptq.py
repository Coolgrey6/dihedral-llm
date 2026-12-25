#!/usr/bin/env python3
"""Benchmark & optionally upload Block-8 Hessian-calibrated GPTQ + E8P checkpoints.

Calibrates strictly on `wikitext-2-raw-v1` TRAIN split and evaluates WikiText-2 TEST PPL
(exact same 32 chunks x 512 tokens as `bench_e8_quant.py`), live 1x T4 VRAM/W/J/tok,
and the 4 diagnostic chat prompts (sqrt_pi, sphere_packing, general_history, math_word_problem).

Usage on Kaggle T4:
  PYTHONUNBUFFERED=1 python scripts/bench_e8p_gptq.py \
    --model meta-llama/Llama-3.1-8B-Instruct --bits 3 \
    --nsamples 64 --seqlen 512 --damp 0.01 \
    --save-dir /kaggle/working/e8p_gptq_llama31_8b/e8p_3b \
    --out /kaggle/working/e8p_gptq_llama31_8b_3b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from dihedral_llm.quant import calibrate_and_pack_model_e8p_gptq, save_packed_e8_layers

DIAGNOSTIC_PROMPTS = [
    ("sqrt_pi", "What is the square root of pi?"),
    (
        "sphere_packing",
        "Explain why optimal sphere packing in 8 dimensions reduces rounding error in neural networks.",
    ),
    (
        "general_history",
        "Briefly summarize the mathematical timeline of the E8 lattice from Korkine and Zolotarev and Thorold Gosset to Maryna Viazovska's 2016 sphere-packing proof.",
    ),
    (
        "math_word_problem",
        "A baker makes 12 trays of 8 muffins and sells 45 in the morning. If he packs the remaining muffins into boxes of 7, how many full boxes and leftover muffins does he have? Show your steps clearly.",
    ),
]


class _PowerSampler:
    def __init__(self, device_index: int = 0, interval_s: float = 0.05) -> None:
        self.samples: List[float] = []
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = None
        self._handle = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._nvml = pynvml
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._nvml is not None and self._handle is not None:
                try:
                    self.samples.append(float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0)
                except Exception:
                    pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return sum(self.samples) / len(self.samples) if self.samples else None


def _load_wikitext_chunks(tokenizer, split: str, seqlen: int, n_chunks: int) -> List[torch.Tensor]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(row["text"] for row in ds if row["text"].strip())
    ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    chunks: List[torch.Tensor] = []
    for i in range(n_chunks):
        s = i * seqlen
        e = s + seqlen
        if e > ids.numel():
            break
        chunks.append(ids[s:e].unsqueeze(0))
    return chunks


@torch.no_grad()
def _eval_ppl(model, chunks: List[torch.Tensor], device: torch.device) -> float:
    total_nll = 0.0
    total_tok = 0
    for ch in chunks:
        inp = ch.to(device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        n_tok = int(inp.shape[1] - 1)
        total_nll += float(out.loss.item()) * n_tok
        total_tok += n_tok
    return math.exp(total_nll / max(total_tok, 1))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Block-8 GPTQ + E8P on real HF LLMs.")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--eval-chunks", type=int, default=32)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--no-refine-scale", action="store_true", default=False)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--upload-repo-id", default=None)
    parser.add_argument("--upload-subdir", default=None)
    parser.add_argument("--out", default="/kaggle/working/e8p_gptq_results.json")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading tokenizer & WikiText-2 train/test for {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    calib_chunks = _load_wikitext_chunks(tok, "train", args.seqlen, args.nsamples)
    eval_chunks = _load_wikitext_chunks(tok, "test", args.seqlen, args.eval_chunks)
    print(f"Loaded {len(calib_chunks)} train calib chunks & {len(eval_chunks)} test eval chunks (len={args.seqlen}).", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, low_cpu_mem_usage=True
    ).eval()

    print(f"\n=== Calibrating & Packing {args.model} with Block-8 GPTQ + E8P ({args.bits}-bit, damp={args.damp}) ===", flush=True)
    stats = calibrate_and_pack_model_e8p_gptq(
        model,
        calib_chunks,
        bits=args.bits,
        group_size=args.group_size,
        damp=args.damp,
        refine_scale=not args.no_refine_scale,
        target_device=device,
        verbose=True,
    )
    print(f"\nPacking summary: {json.dumps(stats)}", flush=True)

    if args.save_dir:
        manifest = save_packed_e8_layers(
            model,
            args.save_dir,
            metadata={
                "base_model": args.model,
                "method": "gptq_e8p",
                "bits": args.bits,
                "group_size": args.group_size,
                "damp": args.damp,
                "nsamples": len(calib_chunks),
                "seqlen": args.seqlen,
                "refine_scale": not args.no_refine_scale,
                "stats": stats,
            },
        )
        print(f"Saved {manifest['n_layers']} layers ({manifest['total_mb']} MB) to {args.save_dir}", flush=True)

    t0 = time.perf_counter()
    ppl = _eval_ppl(model, eval_chunks, device)
    ppl_sec = round(time.perf_counter() - t0, 1)
    vram_mb = (torch.cuda.memory_allocated(device) / 1048576.0) if device.type == "cuda" else 0.0
    print(f"\n=> GPTQ-E8P {args.bits}-bit WikiText-2 TEST PPL: {ppl:.3f} ({ppl_sec}s, VRAM={vram_mb:.1f} MB)", flush=True)

    # Diagnostic chat prompts with NVML power measurement
    prompt_results: List[Dict[str, object]] = []
    for pid, ptext in DIAGNOSTIC_PROMPTS:
        chat_str = tok.apply_chat_template(
            [{"role": "user", "content": ptext}], tokenize=False, add_generation_prompt=True
        )
        inp = tok(chat_str, return_tensors="pt").to(device)
        sampler = _PowerSampler(0) if device.type == "cuda" else None
        if sampler:
            sampler.start()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tg = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inp, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tg
        avg_w = sampler.stop() if sampler else None
        gen_ids = out[0, inp["input_ids"].shape[1] :]
        n_tok = int(gen_ids.shape[0])
        tok_s = n_tok / max(elapsed, 1e-6)
        j_tok = (avg_w / tok_s) if (avg_w is not None and tok_s > 0) else None
        txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        print(f"\n[{pid}] {n_tok} tok | {tok_s:.1f} tok/s | {avg_w:.1f} W | {j_tok:.3f} J/tok" if avg_w else f"\n[{pid}] {n_tok} tok | {tok_s:.1f} tok/s", flush=True)
        print(f"  {txt[:260]}", flush=True)
        prompt_results.append(
            {
                "id": pid,
                "prompt": ptext,
                "text": txt,
                "tokens_generated": n_tok,
                "elapsed_s": round(elapsed, 2),
                "tok_s": round(tok_s, 2),
                "avg_power_w": round(avg_w, 1) if avg_w is not None else None,
                "j_per_token": round(j_tok, 3) if j_tok is not None else None,
            }
        )

    payload = {
        "model": args.model,
        "method": "gptq_e8p",
        "bits": args.bits,
        "group_size": args.group_size,
        "nsamples": len(calib_chunks),
        "seqlen": args.seqlen,
        "damp": args.damp,
        "refine_scale": not args.no_refine_scale,
        "wikitext2_test_ppl": round(ppl, 4),
        "ppl_sec": ppl_sec,
        "vram_alloc_mb": round(vram_mb, 1),
        "stats": stats,
        "prompts": prompt_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved GPTQ-E8P results to {out_path}", flush=True)

    if args.upload_repo_id and args.save_dir:
        from huggingface_hub import HfApi

        sub = args.upload_subdir or f"e8p_{args.bits}b"
        api = HfApi()
        print(f"Uploading {args.save_dir} -> {args.upload_repo_id}/{sub}...", flush=True)
        api.upload_folder(
            folder_path=args.save_dir,
            path_in_repo=sub,
            repo_id=args.upload_repo_id,
            repo_type="model",
            commit_message=f"Update {sub} with Block-8 GPTQ+E8P (WikiText-2 PPL={ppl:.3f})",
        )
        print("Upload complete!", flush=True)

    del model
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
