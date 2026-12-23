"""Sampling helpers."""

from __future__ import annotations

from typing import List, Optional

import torch


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    device: Optional[str] = None,
) -> str:
    model.eval()
    device = device or next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    out = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=max(temperature, 1e-5),
        top_k=top_k,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)


DEFAULT_PROMPTS = [
    "Once upon a time",
    "Lily found a small red ball",
    "The dog wanted to help his friend",
]
