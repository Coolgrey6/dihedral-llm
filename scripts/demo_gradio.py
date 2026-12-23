#!/usr/bin/env python3
"""Minimal Gradio demo for a local checkpoint or Hugging Face Space."""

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
    parser.add_argument("--checkpoint", default=os.environ.get("DIHEDRAL_CHECKPOINT", "runs/tiny_geometry/hf"))
    args = parser.parse_args()

    import gradio as gr

    device = pick_device()
    model, tokenizer = load_model(args.checkpoint, device)

    def _run(prompt, max_new_tokens, temperature):
        return generate_text(model, tokenizer, prompt, int(max_new_tokens), float(temperature), 50, str(device))

    demo = gr.Interface(
        fn=_run,
        inputs=[
            gr.Textbox(label="Prompt", value="Once upon a time"),
            gr.Slider(32, 512, value=160, step=16, label="Max new tokens"),
            gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="Temperature"),
        ],
        outputs=gr.Textbox(label="Sample", lines=12),
        title="Dihedral-E8",
        description="Small causal LM with optional E8 / icosian / clock biases. Samples are a demonstration, not a factual system.",
    )
    demo.launch()


if __name__ == "__main__":
    main()
