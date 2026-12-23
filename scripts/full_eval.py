#!/usr/bin/env python3
"""Full matched evaluation of the finished TinyStories checkpoints."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.data.datasets import PackedTokenStream, collate_batch
from dihedral_llm.data.tokenizer import load_tokenizer
from dihedral_llm.eval.generate import generate_text
from dihedral_llm.eval.metrics import generation_metrics, mean_metrics
from dihedral_llm.models.modeling import DihedralForCausalLM
from dihedral_llm.train.trainer import pick_device

PROMPTS = [
    "Once upon a time",
    "Lily found a small red ball",
    "The dog wanted to help his friend",
    "Tom and Mia went to the park",
    "The little girl was sad because",
    "One day a boy named Ben",
]
LONG_PROMPTS = [
    "Once upon a time",
    "Lily found a small red ball",
]
RUNS = [
    ("baseline", "runs/tiny_baseline/hf", "runs/tiny_baseline/history.json"),
    ("model_a", "runs/tiny_geometry/hf", "runs/tiny_geometry/history.json"),
    ("model_b", "runs/tiny_model_b/hf", "runs/tiny_model_b/history.json"),
]


def history_stats(path: str) -> Dict:
    history = json.load(open(path, encoding="utf-8"))
    vals = [(row["step"], row["val_loss"]) for row in history if "val_loss" in row]
    trains = [row for row in history if "train_loss" in row]
    thresholds = [4.0, 3.5, 3.0, 2.8, 2.6, 2.5, 2.4]
    first_below = {}
    for thr in thresholds:
        hit = next((step for step, loss in vals if loss < thr), None)
        first_below[str(thr)] = hit
    # Trapezoid area under the validation curve, lower is better.
    auc = 0.0
    for (s0, v0), (s1, v1) in zip(vals, vals[1:]):
        auc += 0.5 * (v0 + v1) * (s1 - s0)
    return {
        "final_val_loss": vals[-1][1] if vals else None,
        "final_logged_train_loss": trains[-1]["train_loss"] if trains else None,
        "final_unscaled_train_loss": (trains[-1]["train_loss"] / 4.0) if trains else None,
        "val_curve": [{"step": step, "val_loss": loss} for step, loss in vals],
        "first_step_below": first_below,
        "val_auc": auc,
        "best_val_loss": min(loss for _, loss in vals) if vals else None,
    }


@torch.no_grad()
def score_validation(model, tokenizer, device, max_batches: int = 120, batch_size: int = 8) -> Dict:
    stream = PackedTokenStream(
        "tinystories",
        tokenizer,
        512,
        split="validation",
        streaming=True,
        max_docs=1024,
    )
    loader = DataLoader(stream, batch_size=batch_size, collate_fn=collate_batch)
    official_nll = 0.0
    official_tokens = 0
    aligned_nll = 0.0
    aligned_tokens = 0
    top1 = 0
    top5 = 0
    batches = 0
    model.eval()
    for batch in loader:
        if batches >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, labels=labels)
        logits = out.logits
        # Labels equal input_ids (HF convention). The model shifts once, so
        # logits[t] is scored against token t+1. Score that same pairing here.
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        nll = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        official_nll += float(nll.cpu())
        official_tokens += int(shift_labels.numel())
        aligned_nll += float(nll.cpu())
        aligned_tokens += int(shift_labels.numel())
        pred = shift_logits.argmax(dim=-1)
        top1 += int((pred == shift_labels).sum().cpu())
        top5_idx = shift_logits.topk(5, dim=-1).indices
        top5 += int((top5_idx == shift_labels.unsqueeze(-1)).any(dim=-1).sum().cpu())
        batches += 1
        if batches % 20 == 0:
            print(f"  val batches {batches}/{max_batches}", flush=True)
    official_loss = official_nll / max(official_tokens, 1)
    aligned_loss = aligned_nll / max(aligned_tokens, 1)
    return {
        "batches": batches,
        "batch_size": batch_size,
        "seq_len": 512,
        "official_val_loss": official_loss,
        "official_perplexity": math.exp(official_loss),
        "official_bits_per_token": official_loss / math.log(2),
        "aligned_val_loss": aligned_loss,
        "aligned_perplexity": math.exp(aligned_loss),
        "aligned_bits_per_token": aligned_loss / math.log(2),
        "top1_accuracy": top1 / max(aligned_tokens, 1),
        "top5_accuracy": top5 / max(aligned_tokens, 1),
        "tokens_scored": aligned_tokens,
    }


def generate_suite(model, tokenizer, device, prompts: List[str], max_new_tokens: int, seed: int) -> Dict:
    rows = []
    for prompt in prompts:
        torch.manual_seed(seed)
        if device.type == "mps":
            torch.mps.manual_seed(seed)
        text = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=50,
            device=str(device),
        )
        metrics = generation_metrics(text)
        rows.append({"prompt": prompt, "text": text, "metrics": metrics})
        print(f"  generated {max_new_tokens} from {prompt!r} tokens={int(metrics['n_tokens'])}", flush=True)
    return {
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "temperature": 0.8,
        "top_k": 50,
        "mean": mean_metrics([row["metrics"] for row in rows]),
        "samples": rows,
    }


def main() -> None:
    device = pick_device()
    print(f"device={device}", flush=True)
    report = {
        "device": str(device),
        "dataset": "tinystories validation",
        "tokenizer": "artifacts/tokenizer_8k",
        "runs": {},
    }
    t0 = time.time()
    for name, ckpt, hist in RUNS:
        print(f"== {name} ==", flush=True)
        model = DihedralForCausalLM.from_pretrained(os.path.join(ROOT, ckpt)).to(device)
        tokenizer = load_tokenizer(os.path.join(ROOT, ckpt))
        params = model.count_parameters()
        print(f"params={params:,}", flush=True)
        val = score_validation(model, tokenizer, device)
        print(
            f"official_loss={val['official_val_loss']:.4f} aligned_loss={val['aligned_val_loss']:.4f} "
            f"top1={val['top1_accuracy']:.4f} top5={val['top5_accuracy']:.4f}",
            flush=True,
        )
        gen_256 = generate_suite(model, tokenizer, device, PROMPTS, 256, seed=0)
        gen_1024 = generate_suite(model, tokenizer, device, LONG_PROMPTS, 1024, seed=0)
        report["runs"][name] = {
            "checkpoint": ckpt,
            "parameters": params,
            "history": history_stats(os.path.join(ROOT, hist)),
            "validation": val,
            "generation_256": gen_256,
            "generation_1024": gen_1024,
        }
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    report["elapsed_s"] = time.time() - t0
    out = os.path.join(ROOT, "runs", "full_eval.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
