"""Training loop with mixed precision, checkpointing, and resume."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

from dihedral_llm.data.datasets import PackedTokenStream, collate_batch
from dihedral_llm.data.tokenizer import load_tokenizer
from dihedral_llm.models.config import DihedralConfig, config_from_mapping
from dihedral_llm.models.modeling import DihedralForCausalLM
from dihedral_llm.utils.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from dihedral_llm.utils.receipts import write_receipt


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cosine_lr(step: int, warmup: int, max_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * float(step + 1) / float(max(warmup, 1))
    progress = (step - warmup) / float(max(max_steps - warmup, 1))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return min_lr + (lr - min_lr) * cosine


@torch.no_grad()
def estimate_loss(model, loader, device, max_batches: int = 20) -> float:
    model.eval()
    losses = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids=input_ids, labels=labels)
        losses.append(float(out.loss.detach().cpu()))
    model.train()
    return float(sum(losses) / max(len(losses), 1))


def train_from_config(cfg: Dict[str, Any], resume: bool = False) -> Dict[str, Any]:
    train_cfg = cfg.get("train", {})
    data_cfg = cfg.get("data", {})
    out_dir = train_cfg.get("output_dir", "runs/default")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    device = pick_device()
    tok_name = data_cfg.get("tokenizer", "artifacts/tokenizer_8k")
    if tok_name not in {"gpt2", "openai-community/gpt2"} and not os.path.exists(tok_name):
        print(
            f"tokenizer '{tok_name}' not found; falling back to gpt2. "
            "Train an 8k BPE with scripts/prepare_data.py --train-tokenizer to hit the 20–40M budget."
        )
        tok_name = "gpt2"
    tokenizer = load_tokenizer(tok_name)
    model_cfg = config_from_mapping(cfg)
    if tokenizer.vocab_size and model_cfg.vocab_size != tokenizer.vocab_size:
        # Keep the embedding table aligned with the tokenizer actually loaded.
        model_cfg.vocab_size = tokenizer.vocab_size
    model = DihedralForCausalLM(model_cfg).to(device)
    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing = True

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 3e-4)),
        betas=(0.9, 0.95),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
    )
    use_cuda = device.type == "cuda"
    amp_dtype = torch.float16 if use_cuda else torch.float32
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    start_step = 0
    resumed_history = []
    if resume:
        ckpt = latest_checkpoint(out_dir)
        if ckpt:
            payload = load_checkpoint(ckpt, model, optimizer, scaler, map_location=str(device))
            start_step = int(payload.get("step", 0))
            resumed_history = list((payload.get("metrics") or {}).get("history") or [])
            print(f"resumed from {ckpt} at step {start_step}")

    seq_len = int(data_cfg.get("seq_len", model_cfg.max_seq_len))
    train_stream = PackedTokenStream(
        dataset_name=data_cfg.get("dataset", "tinystories"),
        tokenizer=tokenizer,
        seq_len=seq_len,
        split=data_cfg.get("train_split", "train"),
        streaming=bool(data_cfg.get("streaming", True)),
        max_docs=data_cfg.get("max_docs"),
    )
    val_stream = PackedTokenStream(
        dataset_name=data_cfg.get("dataset", "tinystories"),
        tokenizer=tokenizer,
        seq_len=seq_len,
        split=data_cfg.get("val_split", "validation"),
        streaming=bool(data_cfg.get("streaming", True)),
        max_docs=data_cfg.get("max_val_docs", 256),
    )
    batch_size = int(train_cfg.get("batch_size", 8))
    train_loader = DataLoader(train_stream, batch_size=batch_size, collate_fn=collate_batch)
    val_loader = DataLoader(val_stream, batch_size=batch_size, collate_fn=collate_batch)

    max_steps = int(train_cfg.get("max_steps", 2000))
    warmup = int(train_cfg.get("warmup_steps", 100))
    accum = int(train_cfg.get("grad_accum", 4))
    log_every = int(train_cfg.get("log_every", 20))
    eval_every = int(train_cfg.get("eval_every", 200))
    save_every = int(train_cfg.get("save_every", 200))
    lr = float(train_cfg.get("lr", 3e-4))
    min_lr = float(train_cfg.get("min_lr", 3e-5))
    clip = float(train_cfg.get("grad_clip", 1.0))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    history = resumed_history
    step = start_step
    micro = 0
    t0 = time.time()
    running = 0.0
    data_iter = iter(train_loader)

    print(
        f"device={device} params={model.count_parameters():,} "
        f"geometry={model_cfg.use_geometry} seq={seq_len} batch={batch_size}x{accum}"
    )

    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss / accum
        scaler.scale(loss).backward()
        running += float(loss.detach().cpu()) * accum
        micro += 1
        if micro % accum != 0:
            continue

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        lr_now = cosine_lr(step, warmup, max_steps, lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % log_every == 0:
            avg = running / log_every
            running = 0.0
            elapsed = time.time() - t0
            row = {"step": step, "train_loss": avg, "lr": lr_now, "elapsed_s": elapsed}
            history.append(row)
            print(f"step {step:6d}  loss {avg:.4f}  lr {lr_now:.2e}  {elapsed:.1f}s")

        if step % eval_every == 0 or step == max_steps:
            val = estimate_loss(model, val_loader, device)
            print(f"step {step:6d}  val_loss {val:.4f}")
            history.append({"step": step, "val_loss": val})

        if step % save_every == 0 or step == max_steps:
            ckpt_path = os.path.join(out_dir, f"step_{step:07d}.pt")
            save_checkpoint(ckpt_path, model, optimizer, scaler, step, cfg, {"history": history})
            save_checkpoint(os.path.join(out_dir, "last.pt"), model, optimizer, scaler, step, cfg, {"history": history})
            model.save_pretrained(os.path.join(out_dir, "hf"))
            tokenizer.save_pretrained(os.path.join(out_dir, "hf"))

    hist_path = os.path.join(out_dir, "history.json")
    with open(hist_path, "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    receipt = write_receipt(
        os.path.join(out_dir, "run.car.json"),
        kind="train",
        config=cfg,
        metrics={"steps": step, "history_tail": history[-5:]},
        files=[hist_path, os.path.join(out_dir, "last.pt"), os.path.join(out_dir, "config.json")],
    )
    return {"steps": step, "history": history, "receipt": receipt, "output_dir": out_dir}
