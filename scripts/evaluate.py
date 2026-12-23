#!/usr/bin/env python3
"""Evaluate a checkpoint: validation loss, samples, repetition metrics."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.data.datasets import PackedTokenStream, collate_batch
from dihedral_llm.data.tokenizer import load_tokenizer
from dihedral_llm.eval.generate import DEFAULT_PROMPTS, generate_text
from dihedral_llm.eval.metrics import generation_metrics, mean_metrics
from dihedral_llm.models.modeling import DihedralForCausalLM
from dihedral_llm.train.trainer import estimate_loss, pick_device
from dihedral_llm.utils.checkpoint import load_checkpoint
from dihedral_llm.utils.receipts import write_receipt


def load_model(path: str, device):
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")):
        model = DihedralForCausalLM.from_pretrained(path)
        tok = load_tokenizer(path)
        return model.to(device), tok
    payload = torch.load(path, map_location="cpu")
    from dihedral_llm.models.config import config_from_mapping

    cfg = config_from_mapping(payload["config"])
    model = DihedralForCausalLM(cfg)
    load_checkpoint(path, model)
    tok_name = payload["config"].get("data", {}).get("tokenizer", "gpt2")
    return model.to(device), load_tokenizer(tok_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="tinystories")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", default="runs/eval.json")
    args = parser.parse_args()

    device = pick_device()
    model, tokenizer = load_model(args.checkpoint, device)
    stream = PackedTokenStream(args.dataset, tokenizer, args.seq_len, split="validation", streaming=True, max_docs=128)
    loader = DataLoader(stream, batch_size=4, collate_fn=collate_batch)
    val = estimate_loss(model, loader, device, max_batches=20)

    samples = []
    metric_rows = []
    for prompt in DEFAULT_PROMPTS:
        text = generate_text(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens, device=str(device))
        metrics = generation_metrics(text)
        samples.append({"prompt": prompt, "text": text, "metrics": metrics})
        metric_rows.append(metrics)
        print("=" * 60)
        print(text)

    result = {
        "checkpoint": args.checkpoint,
        "val_loss": val,
        "generation": mean_metrics(metric_rows),
        "samples": samples,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    write_receipt(args.out.replace(".json", ".car.json"), kind="eval", config={"checkpoint": args.checkpoint}, metrics=result, files=[args.out])
    print("val_loss", val)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
