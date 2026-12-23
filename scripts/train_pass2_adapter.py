#!/usr/bin/env python3
"""Pass 2: zero-initialized Dihedral-E8 adapter vs. parameter-matched control on a real LLM.

Loads a pretrained causal LM, freezes every base weight, and compares:
  1. untouched base model (no adapter)
  2. base + parameter-matched control adapter
  3. base + Dihedral-E8 adapter

Each adapter is trained on GSM8K train, then scored on held-out GSM8K test items
for answer loss and exact final-number accuracy. Adapter checkpoints are saved
as small .pt files for the live side-by-side arena.

Kaggle (T4, internet on):
  !python scripts/train_pass2_adapter.py --model Qwen/Qwen2.5-1.5B-Instruct

Offline smoke test (no downloads):
  python scripts/train_pass2_adapter.py --model runs/pass2_smoke/model \
      --local-json runs/pass2_smoke/data.json --steps 3 --val-loss-n 2 --val-gen-n 2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.adapters import attach_adapters, count_trainable_parameters, save_adapter_weights


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_rows(args) -> Tuple[List[Dict], List[Dict]]:
    """Return (train_rows, test_rows), each a list of {'question', 'answer'} dicts."""
    if args.local_json:
        with open(args.local_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["train"], data["test"]
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    return list(ds["train"]), list(ds["test"])


def format_prompt(question: str) -> str:
    return (
        "Solve the following math problem step by step. "
        "End your response with '#### <number>'.\n\n"
        f"Question: {question}\n\nSolution:\n"
    )


def extract_number(text: str) -> Optional[str]:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def encode_example(tokenizer, question: str, answer: str, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize prompt + answer; loss only on answer tokens (prompt masked to -100)."""
    prompt = format_prompt(question)
    full = prompt + answer + (tokenizer.eos_token or "")
    p_len = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    f_ids = tokenizer(full, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
    labels = [-100] * min(p_len, len(f_ids)) + f_ids[min(p_len, len(f_ids)):]
    return torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def eval_answer_loss(model, tokenizer, rows: List[Dict], max_len: int, device: torch.device) -> float:
    model.eval()
    losses = []
    for row in rows:
        ids, lbl = encode_example(tokenizer, row["question"], row["answer"], max_len)
        out = model(input_ids=ids.unsqueeze(0).to(device), labels=lbl.unsqueeze(0).to(device))
        losses.append(float(out.loss.item()))
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def eval_exact_accuracy(model, tokenizer, rows: List[Dict], device: torch.device, max_new_tokens: int) -> float:
    model.eval()
    correct = 0
    for row in rows:
        enc = tokenizer(format_prompt(row["question"]), return_tensors="pt")
        inputs = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        completion = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred, gold = extract_number(completion), extract_number(row["answer"])
        if pred is not None and gold is not None and pred == gold:
            correct += 1
    return 100.0 * correct / max(len(rows), 1)


def load_base(model_name: str, device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    return model, tokenizer


def train_adapter(kind: str, args, train_rows, test_rows, device: torch.device) -> Dict:
    print(f"\n=== Training kind={kind} (rank={args.rank}, steps={args.steps}, seed={args.seed}) ===", flush=True)
    torch.manual_seed(args.seed)
    model, tokenizer = load_base(args.model, device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    adapters = attach_adapters(model, kind=kind, rank=args.rank, freeze_base=True)
    trainable, total = count_trainable_parameters(model)
    print(f"  trainable={trainable:,} / total={total:,} ({100.0 * trainable / total:.4f}%)", flush=True)

    opt = torch.optim.AdamW(adapters.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for g in range(args.grad_accum):
            row = train_rows[((step - 1) * args.grad_accum + g) % len(train_rows)]
            ids, lbl = encode_example(tokenizer, row["question"], row["answer"], args.max_len)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=ids.unsqueeze(0).to(device), labels=lbl.unsqueeze(0).to(device))
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(out.loss.item()) / args.grad_accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(adapters.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == args.steps:
            print(f"  step {step:4d}/{args.steps}  train_loss {step_loss:.4f}  elapsed {time.time() - t0:.0f}s", flush=True)

    model.config.use_cache = True
    val_loss = eval_answer_loss(model, tokenizer, test_rows[: args.val_loss_n], args.max_len, device)
    exact = eval_exact_accuracy(model, tokenizer, test_rows[: args.val_gen_n], device, args.max_new_tokens)
    print(f"  {kind}: val_loss={val_loss:.4f}  exact_acc={exact:.1f}%", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {
        "base_model": args.model,
        "kind": kind,
        "rank": args.rank,
        "steps": args.steps,
        "seed": args.seed,
        "trainable_params": trainable,
        "val_loss": val_loss,
        "exact_acc": exact,
    }
    save_adapter_weights(adapters, os.path.join(args.out_dir, f"{kind}_adapter.pt"), meta=meta)

    del model, adapters, opt, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--local-json", default="", help="offline data: {'train': [...], 'test': [...]}")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--val-loss-n", type=int, default=100)
    p.add_argument("--val-gen-n", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="runs/pass2_gsm8k")
    args = p.parse_args()

    device = pick_device()
    print(f"Pass 2 | model={args.model} | device={device}", flush=True)
    train_rows, test_rows = load_rows(args)
    print(f"  train={len(train_rows)} test={len(test_rows)}", flush=True)

    # Untouched base model (no adapter)
    model, tokenizer = load_base(args.model, device)
    base_loss = eval_answer_loss(model, tokenizer, test_rows[: args.val_loss_n], args.max_len, device)
    base_acc = eval_exact_accuracy(model, tokenizer, test_rows[: args.val_gen_n], device, args.max_new_tokens)
    print(f"\nuntouched_base: val_loss={base_loss:.4f}  exact_acc={base_acc:.1f}%", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ctrl = train_adapter("control", args, train_rows, test_rows, device)
    e8 = train_adapter("e8", args, train_rows, test_rows, device)

    summary = {
        "untouched_base": {"val_loss": base_loss, "exact_acc": base_acc},
        "control_adapter": ctrl,
        "e8_adapter": e8,
    }
    with open(os.path.join(args.out_dir, "pass2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PASS 2 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
