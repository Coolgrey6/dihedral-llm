#!/usr/bin/env python3
"""Optional: train a compact BPE tokenizer on TinyStories."""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.data.tokenizer import train_bpe_tokenizer


def iter_tinystories(max_docs: int):
    from datasets import load_dataset

    data = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for i, example in enumerate(data):
        if i >= max_docs:
            break
        text = example.get("text") or ""
        if text:
            yield text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-tokenizer", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-docs", type=int, default=50000)
    parser.add_argument("--out", default="artifacts/tokenizer_8k")
    args = parser.parse_args()
    if not args.train_tokenizer:
        parser.error("pass --train-tokenizer")
    tok = train_bpe_tokenizer(iter_tinystories(args.max_docs), args.vocab_size, args.out)
    print(f"saved tokenizer vocab={tok.vocab_size} to {args.out}")
    print("Set data.tokenizer to this directory and model.vocab_size to", tok.vocab_size)


if __name__ == "__main__":
    main()
