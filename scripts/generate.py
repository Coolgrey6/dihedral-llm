#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.data.tokenizer import load_tokenizer
from dihedral_llm.eval.generate import generate_text
from dihedral_llm.models.config import config_from_mapping
from dihedral_llm.models.modeling import DihedralForCausalLM
from dihedral_llm.train.trainer import pick_device
from dihedral_llm.utils.checkpoint import load_checkpoint


def load_model(path: str, device):
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")):
        model = DihedralForCausalLM.from_pretrained(path)
        tok = load_tokenizer(path)
        return model.to(device), tok
    payload = torch.load(path, map_location="cpu")
    cfg = config_from_mapping(payload["config"])
    model = DihedralForCausalLM(cfg)
    load_checkpoint(path, model)
    tok_name = payload["config"].get("data", {}).get("tokenizer", "gpt2")
    return model.to(device), load_tokenizer(tok_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    device = pick_device()
    model, tokenizer = load_model(args.checkpoint, device)
    print(generate_text(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_k, str(device)))


if __name__ == "__main__":
    main()
