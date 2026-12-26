#!/usr/bin/env python3
"""Pre-pack Llama-3.1-8B-Instruct (or any HF CausalLM) into compact E8P layers and upload to HF Hub.

By default, creates a PRIVATE Hugging Face model repo to comply with Meta's Llama 3.1 license.
Pre-packing once on Kaggle cuts HF ZeroGPU Space cold starts from ~8 min down to ~15 seconds.

Usage on Kaggle GPU:
  PYTHONUNBUFFERED=1 python scripts/pack_and_upload_llama_hf.py \
    --repo-id you-are-ok-enough/llama-3.1-8b-dihedral-e8p-packed \
    --bits 3 4 --group-size 64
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


def _write_repo_card(out_root: Path, model_name: str, bits_list: list[int], group_size: int) -> None:
    card = f"""---
license: llama3.1
tags:
  - quantization
  - e8-lattice
  - dihedral-e8
  - triton
---

# Dihedral-E₈ Packed `E8P` Layers for `{model_name}`

Pre-packed 2 KiB L1-resident `E8P` / Residual-E₈ linear layer bundles (`group_size={group_size}`, bits={bits_list})
generated with [`Coolgrey6/dihedral-llm`](https://github.com/Coolgrey6/dihedral-llm).

- Contains **only** the packed linear layer tensors (`e8p_layers.safetensors`) + `e8p_manifest.json`.
- Intended to be loaded into a single frozen `{model_name}` skeleton via `load_packed_e8_layers` + `install_submodules`.
- **Built with Meta Llama 3.1.** Derivative weights remain subject to the Meta Llama 3.1 Community License.
"""
    (out_root / "README.md").write_text(card, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-pack E8P layers and upload to Hugging Face Hub.")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--repo-id", required=True, help="HF model repo ID, e.g. user/llama-3.1-8b-e8p-packed")
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--refine-scale", action="store_true", default=False)
    parser.add_argument("--gptq", action="store_true", default=False, help="Use Block-8 GPTQ calibration (saves into e8p_{b}b_gptq/).")
    parser.add_argument("--n-calib", type=int, default=64, help="WikiText-2 train calibration chunks for --gptq.")
    parser.add_argument("--calib-seq-len", type=int, default=512)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--out-dir", default="/kaggle/working/e8p_packed_llama")
    parser.add_argument("--public", action="store_true", default=False, help="Make HF repo public (default: private).")
    parser.add_argument("--no-upload", action="store_true", default=False)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.model)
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

    for b in args.bits:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sub_name = f"e8p_{b}b_gptq" if args.gptq else f"e8p_{b}b"
        print(
            f"\n=== Packing {args.model} -> {sub_name} (device={device}, gptq={args.gptq}, refine_scale={args.refine_scale}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, low_cpu_mem_usage=True
        ).eval()
        if args.gptq:
            assert calib_chunks is not None
            stats = calibrate_and_pack_model_e8p_gptq(
                model,
                calib_chunks,
                bits=b,
                group_size=args.group_size,
                damp=args.damp,
                refine_scale=True,
                target_device=device if device.type == "cuda" else None,
                verbose=True,
                codec="e8p",
                fuse_projections=False,  # save unfused with shared sibling seeds so Arena fuses zero-copy!
            )
        else:
            stats = pack_model_linear_weights(
                model,
                bits=b,
                group_size=args.group_size,
                refine_scale=args.refine_scale,
                codec="e8p",
                target_device=device if device.type == "cuda" else None,
                fuse_projections=False,  # shared sibling seeds enable zero-copy fusion on load!
                verbose=True,
            )
        pack_sec = round(time.perf_counter() - t0, 1)

        # Quick 1-token forward sanity check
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
                "refine_scale": True if args.gptq else args.refine_scale,
                "gptq": args.gptq,
                "codec": "e8p",
                "pack_sec": pack_sec,
                "stats": stats,
            },
        )
        print(
            f"  Saved {manifest['n_layers']} layers ({manifest['total_mb']} MB, ratio={stats['compression_ratio']}x) "
            f"to {sub_dir} in {pack_sec:.1f}s",
            flush=True,
        )
        del model
        gc.collect()

    _write_repo_card(out_root, args.model, args.bits, args.group_size)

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
        commit_message=f"Upload pre-packed E8P layers ({args.bits}b, G={args.group_size}) for {args.model}",
    )
    print("Upload complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
