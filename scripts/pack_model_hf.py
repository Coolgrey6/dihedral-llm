#!/usr/bin/env python3
"""Generic multi-model Dihedral-E8 (`E8P`) packer & Hugging Face uploader.

Works with dense models (Llama, Qwen3-32B, DeepSeek-R1-Distill, Mistral) and
standard `nn.Linear`-expert MoE models (Qwen3-MoE, GLM-4.5-Air, DeepSeek-MoE).
Automatically excludes `lm_head`, `router`, `gate`, and `shared_expert_gate` so
MoE routing stays full-precision FP16/BF16.

Examples:
  # DeepSeek-R1-Distill-Llama-70B (MIT) at 3-bit & 4-bit (dry run locally):
  PYTHONUNBUFFERED=1 python scripts/pack_model_hf.py \
    --model deepseek-ai/DeepSeek-R1-Distill-Llama-70B \
    --repo-id you-are-ok-enough/DeepSeek-R1-Distill-Llama-70B-Dihedral-E8P \
    --bits 3 4 --license mit --gptq --public

  # Qwen3-32B (Apache 2.0) at 2/3/4-bit:
  PYTHONUNBUFFERED=1 python scripts/pack_model_hf.py \
    --model Qwen/Qwen3-32B \
    --repo-id you-are-ok-enough/Qwen3-32B-Dihedral-E8P \
    --bits 2 3 4 --license apache-2.0 --gptq --public

  # Qwen3-235B-A22B (Apache 2.0 MoE) at 2-bit & 3-bit:
  PYTHONUNBUFFERED=1 python scripts/pack_model_hf.py \
    --model Qwen/Qwen3-235B-A22B \
    --repo-id you-are-ok-enough/Qwen3-235B-A22B-Dihedral-E8P \
    --bits 2 3 --license apache-2.0 --public
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from dihedral_llm.quant import (
    calibrate_and_pack_model_e8p_gptq,
    pack_model_linear_weights,
    save_packed_e8_layers,
)


def _write_repo_card(
    out_root: Path,
    model_name: str,
    bits_list: list[int],
    group_size: int,
    license_name: str,
    bundle_rows: list[dict[str, object]],
) -> None:
    rows_md = "\n".join(
        f"| `{r['subdir']}` | {r['bits']}-bit | {r['packed_mb']} MB | {r['ratio']}× | {r['n_layers']} |"
        for r in bundle_rows
    )
    card = f"""---
license: {license_name}
tags:
  - quantization
  - e8-lattice
  - dihedral-e8
  - dp4a
  - green-ai
  - vllm
---

# Dihedral-E₈ Packed `E8P` Bundle — `{model_name}`

Pre-packed 8D **E₈ lattice (`E8P`)** quantized weights (`group_size={group_size}`, bits={bits_list})
generated with **Dihedral-E₈** (exact RMSNorm gauge-spike folding + shared-memory DP4A CUDA kernels).

> **Deploy privately in 1 click on [GreenAIHosting.com](https://greenaihosting.com)** —
> dedicated single-GPU hosting with flat pricing, unlimited seats, Zero Data Retention,
> HIPAA-ready technical safeguards, TOTP MFA, auto-sleep, and live NVML energy receipts.

## Packed Artifacts

| Subfolder | Bits | Packed Size | Compression vs FP16 | Layers Packed |
| :--- | :--- | :--- | :--- | :--- |
{rows_md}

## How to Load

```python
from dihedral_llm.quant import load_packed_causal_lm, fuse_packed_transformer_projections

model, manifest = load_packed_causal_lm(
    "{model_name}",
    packed_dir="./e8p_{bits_list[0]}b",
    device="cuda:0",
)
fuse_packed_transformer_projections(model)
```

## Licensing

- Derived from `{model_name}` under the `{license_name}` license.
- All router/gate layers (`router`, `gate`, `shared_expert_gate`) and `lm_head` remain unquantized FP16/BF16.
"""
    (out_root / "README.md").write_text(card, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generic Dihedral-E8 packer & Hugging Face uploader.")
    parser.add_argument("--model", required=True, help="Source Hugging Face model ID or local path.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo ID.")
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--license", default="apache-2.0", choices=["apache-2.0", "mit", "llama3.1", "llama3.3"])
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=["lm_head", "router", "gate", "shared_expert_gate"],
        help="Exact module names or leaf names to keep unquantized FP16/BF16.",
    )
    parser.add_argument("--refine-scale", action="store_true", default=True)
    parser.add_argument("--gptq", action="store_true", default=False, help="Use Block-8 GPTQ calibration.")
    parser.add_argument("--n-calib", type=int, default=64)
    parser.add_argument("--calib-seq-len", type=int, default=512)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument("--out-dir", default="./e8p_packed_out")
    parser.add_argument("--public", action="store_true", default=False, help="Publish HF repo publicly (MIT/Apache 2.0 only).")
    parser.add_argument("--no-upload", action="store_true", default=False)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    calib_chunks = None
    if args.gptq:
        from datasets import load_dataset

        print(f"Loading {args.n_calib} WikiText-2 train chunks (len={args.calib_seq_len}) for Block-8 GPTQ...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(t for t in ds["text"] if t)
        ids = tok(text, return_tensors="pt")["input_ids"][0]
        n_avail = min(args.n_calib, ids.numel() // args.calib_seq_len)
        calib_chunks = [ids[i * args.calib_seq_len : (i + 1) * args.calib_seq_len].unsqueeze(0) for i in range(n_avail)]

    bundle_rows: list[dict[str, object]] = []
    for b in args.bits:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sub_name = f"e8p_{b}b_gptq" if args.gptq else f"e8p_{b}b"
        print(
            f"\n=== Packing {args.model} -> {sub_name} (device={device}, bits={b}, gptq={args.gptq}, exclude={args.exclude}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
            trust_remote_code=args.trust_remote_code,
        ).eval()

        if args.gptq:
            assert calib_chunks is not None
            stats = calibrate_and_pack_model_e8p_gptq(
                model,
                calib_chunks,
                bits=b,
                group_size=args.group_size,
                exclude=tuple(args.exclude),
                damp=args.damp,
                refine_scale=True,
                target_device=device if device.type == "cuda" else None,
                verbose=True,
                codec="e8p",
                fuse_projections=False,
            )
        else:
            stats = pack_model_linear_weights(
                model,
                bits=b,
                group_size=args.group_size,
                exclude=tuple(args.exclude),
                refine_scale=args.refine_scale,
                codec="e8p",
                target_device=device if device.type == "cuda" else None,
                fuse_projections=False,
                verbose=True,
            )
        pack_sec = round(time.perf_counter() - t0, 1)

        inp = tok("Hello", return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model(**inp)
            assert torch.isfinite(out.logits).all(), f"Non-finite logits for {sub_name}!"

        sub_dir = out_root / sub_name
        manifest = save_packed_e8_layers(
            model,
            str(sub_dir),
            metadata={
                "base_model": args.model,
                "bits": b,
                "group_size": args.group_size,
                "license": args.license,
                "exclude": list(args.exclude),
                "refine_scale": True if args.gptq else args.refine_scale,
                "gptq": args.gptq,
                "codec": "e8p",
                "pack_sec": pack_sec,
                "stats": stats,
            },
        )
        bundle_rows.append(
            {
                "subdir": sub_name,
                "bits": b,
                "packed_mb": manifest["total_mb"],
                "ratio": stats["compression_ratio"],
                "n_layers": manifest["n_layers"],
            }
        )
        print(
            f"  Saved {manifest['n_layers']} layers ({manifest['total_mb']} MB, ratio={stats['compression_ratio']}x) "
            f"to {sub_dir} in {pack_sec:.1f}s",
            flush=True,
        )
        del model
        gc.collect()

    _write_repo_card(out_root, args.model, args.bits, args.group_size, args.license, bundle_rows)

    if args.no_upload:
        print(f"\nSkipped upload (--no-upload). Bundle ready at {out_root}")
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    print(
        f"\nUploading {out_root} -> https://huggingface.co/{args.repo_id} (private={not args.public})...",
        flush=True,
    )
    api.upload_folder(
        folder_path=str(out_root),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload Dihedral-E8 packed layers ({args.bits}b, G={args.group_size}) for {args.model}",
    )
    print("Upload complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
