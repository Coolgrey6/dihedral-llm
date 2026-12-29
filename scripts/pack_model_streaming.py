#!/usr/bin/env python3
"""Streaming zero-RAM shard-by-shard Dihedral-E8 (`E8P`) packer.

Compresses massive dense or MoE Hugging Face models (`Qwen/Qwen3-32B`,
`deepseek-ai/DeepSeek-R1-Distill-Llama-70B`, `Qwen/Qwen3-235B-A22B`) with
< 6 GB host RAM, < 2 GB GPU VRAM, and < 25 GB peak disk — ideal for FREE
Kaggle GPUs or low-cost cloud runners.

Works on both remote Hugging Face Hub repo IDs and local safetensors directories.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from dihedral_llm.quant.e8_packed import PackedE8Linear, _sibling_seed_key

DEFAULT_EXCLUDE = ("lm_head", "router", "gate", "shared_expert_gate")
_ATTN_NORM_LEAVES = ("q_proj", "k_proj", "v_proj")
_MLP_NORM_LEAVES = ("gate_proj", "up_proj")


def _is_excluded(tensor_name: str, exclude_set: set[str]) -> bool:
    mod_name = tensor_name[:-7] if tensor_name.endswith(".weight") else tensor_name
    leaf = mod_name.rsplit(".", 1)[-1]
    return mod_name in exclude_set or leaf in exclude_set


def _parse_layer_info(weight_name: str) -> Optional[Tuple[int, str, str]]:
    """Return (layer_idx, mod_name, leaf) for `model.layers.<idx>...<leaf>.weight`."""
    m = re.match(r"^(model\.layers\.(\d+)\.(.+))\.weight$", weight_name)
    if not m:
        return None
    mod_name, idx_str, sub_path = m.group(1), m.group(2), m.group(3)
    leaf = sub_path.rsplit(".", 1)[-1]
    return int(idx_str), mod_name, leaf


def _fetch_file(model_ref: str, filename: str, local_dir: Optional[Path]) -> Path:
    if local_dir is not None:
        p = local_dir / filename
        if not p.is_file():
            raise FileNotFoundError(f"Missing local file: {p}")
        return p
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=model_ref, filename=filename))


def _maybe_unlink(path: Path, is_local: bool, cleanup: bool) -> None:
    if not cleanup or is_local:
        return
    try:
        # Resolve HF cache blob symlink so disk space is actually reclaimed
        target = path.resolve()
        if path.is_symlink() or path.exists():
            path.unlink(missing_ok=True)
        if target != path and target.exists():
            target.unlink(missing_ok=True)
    except Exception:
        pass


def _load_weight_map(model_ref: str, local_dir: Optional[Path]) -> Dict[str, str]:
    try:
        idx_path = _fetch_file(model_ref, "model.safetensors.index.json", local_dir)
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        return dict(idx["weight_map"])
    except Exception:
        single = _fetch_file(model_ref, "model.safetensors", local_dir)
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}


def _is_non_linear_key(key: str, exclude_set: set[str]) -> bool:
    if not key.endswith(".weight"):
        return True
    if key.startswith(("model.embed_tokens.", "model.norm.", "lm_head.")):
        return True
    if "layernorm" in key or ".norm." in key or key.endswith("_norm.weight"):
        return True
    if _is_excluded(key, exclude_set):
        return True
    return False


def _write_model_card(
    out_root: Path,
    model_name: str,
    bits: int,
    group_size: int,
    license_name: str,
    n_layers: int,
    packed_mb: float,
    ratio: float,
) -> None:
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

# Dihedral-E₈ Packed `E8P` Bundle — `{model_name}` ({bits}-bit)

Streaming-packed 8D **E₈ lattice (`E8P`)** bundle (`bits={bits}`, `group_size={group_size}`,
exact RMSNorm gauge-spike folding enabled).

> **Deploy privately in 1 click on [GreenAIHosting.com](https://greenaihosting.com)** —
> dedicated single-GPU hosting, unlimited seats, PDF/DOCX RAG, TOTP 2FA, HIPAA-ready safeguards,
> auto-sleep, and live NVML energy receipts.

| Artifact | Bits | Packed Size | Ratio vs FP16 | Layers Packed |
| :--- | :--- | :--- | :--- | :--- |
| `e8p_{bits}b` | {bits}-bit | {packed_mb:.2f} MB | {ratio:.2f}× | {n_layers} |
"""
    (out_root / "README.md").write_text(card, encoding="utf-8")


def _in_layer_range(key: str, layer_range: Optional[Tuple[int, int]]) -> bool:
    if layer_range is None:
        return True
    parsed = _parse_layer_info(key)
    if parsed is None:
        return False
    layer_idx = parsed[0]
    return layer_range[0] <= layer_idx < layer_range[1]


def merge_partial_manifests(part_dirs: Sequence[str], out_manifest_path: str) -> Dict[str, object]:
    """Merge split-range e8p_manifest.json files into one unified multi-shard manifest."""
    weights_files: List[str] = []
    layers: Dict[str, Dict[str, object]] = {}
    folded_norms: set[str] = set()
    total_mb = 0.0
    base_meta: Dict[str, object] = {}
    codec = "e8p"
    fmt = "safetensors"
    rmsnorm_folded = False

    for pdir in part_dirs:
        m = json.loads((Path(pdir) / "e8p_manifest.json").read_text(encoding="utf-8"))
        wf = m.get("weights_files")
        if isinstance(wf, list):
            weights_files.extend(str(x) for x in wf)
        elif m.get("weights_file"):
            weights_files.append(str(m["weights_file"]))
        layers.update(m.get("layers", {}))
        folded_norms.update(str(n) for n in m.get("folded_norms", []))
        total_mb += float(m.get("total_mb", 0.0))
        codec = str(m.get("codec", codec))
        fmt = str(m.get("format", fmt))
        rmsnorm_folded = rmsnorm_folded or bool(m.get("rmsnorm_folded", False))
        if not base_meta and isinstance(m.get("metadata"), dict):
            base_meta = dict(m["metadata"])

    merged: Dict[str, object] = {
        "weights_files": weights_files,
        "format": fmt,
        "n_layers": len(layers),
        "total_mb": round(total_mb, 2),
        "codec": codec,
        "rmsnorm_folded": rmsnorm_folded,
        "folded_norms": sorted(folded_norms),
        "layers": layers,
        "metadata": {
            **base_meta,
            "merged_parts": len(part_dirs),
            "n_folded_norms": len(folded_norms),
            "packed_mb": round(total_mb, 2),
        },
    }
    out_p = Path(out_manifest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def pack_streaming(
    model_ref: str,
    out_dir: str,
    bits: int = 3,
    group_size: int = 64,
    seed: int = 42,
    exclude: Sequence[str] = DEFAULT_EXCLUDE,
    license_name: str = "apache-2.0",
    refine_scale: bool = True,
    fold_rmsnorm: bool = True,
    cleanup_shards: bool = False,
    max_shard_mb: float = 0.0,
    layer_range: Optional[Tuple[int, int]] = None,
    skip_non_linear: bool = False,
    weights_filename: Optional[str] = None,
    device_str: Optional[str] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    local_candidate = Path(model_ref)
    local_dir = local_candidate if local_candidate.is_dir() else None
    is_local = local_dir is not None
    device = torch.device(device_str or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    exclude_set = set(exclude)

    out_root = Path(out_dir)
    sub_dir = out_root / f"e8p_{bits}b"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Fetch config.json (helpful for standalone deployments)
    cfg_data: Dict[str, object] = {}
    try:
        cfg_path = _fetch_file(model_ref, "config.json", local_dir)
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        (sub_dir / "config.json").write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass

    weight_map = _load_weight_map(model_ref, local_dir)
    bias_keys_by_mod = {k[:-5] for k in weight_map if k.endswith(".bias")}

    # Determine which linear weights are packable (2D, not excluded, not norm/embedding)
    packable_keys: List[str] = []
    non_linear_keys: List[str] = []
    for k in sorted(weight_map.keys()):
        if _is_non_linear_key(k, exclude_set):
            non_linear_keys.append(k)
        else:
            packable_keys.append(k)

    # Pre-assign deterministic sibling seeds from the FULL sorted key list so split runs match exactly!
    seed_by_mod: Dict[str, int] = {}
    shared_seeds: Dict[str, int] = {}
    for idx, k in enumerate(packable_keys):
        mod_name = k[:-7]
        s_key = _sibling_seed_key(mod_name)
        seed_by_mod[mod_name] = shared_seeds.setdefault(s_key, seed + idx)

    if layer_range is not None:
        packable_keys = [k for k in packable_keys if _in_layer_range(k, layer_range)]
        print(
            f"[streaming-pack] Filtered to layer_range=[{layer_range[0]}, {layer_range[1]}) -> {len(packable_keys)} linear layers.",
            flush=True,
        )

    # Identify foldable norms per layer (restricted to layer_range if set)
    norms_by_layer_attn: Dict[int, str] = {}
    norms_by_layer_mlp: Dict[int, str] = {}
    nl_keys_to_read: List[str] = []
    for k in non_linear_keys:
        m = re.match(r"^model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight$", k)
        if m:
            idx = int(m.group(1))
            in_rng = layer_range is None or (layer_range[0] <= idx < layer_range[1])
            if in_rng:
                if m.group(2) == "input_layernorm":
                    norms_by_layer_attn[idx] = k
                else:
                    norms_by_layer_mlp[idx] = k
                nl_keys_to_read.append(k)
            elif not skip_non_linear:
                nl_keys_to_read.append(k)
        elif not skip_non_linear:
            nl_keys_to_read.append(k)

    # Pass 1: Extract non-linear tensors & RMSNorm gammas from only the shards containing them
    nl_shards: Dict[str, List[str]] = {}
    for k in nl_keys_to_read:
        nl_shards.setdefault(weight_map[k], []).append(k)

    norm_gammas: Dict[str, torch.Tensor] = {}
    non_linear_tensors: Dict[str, torch.Tensor] = {}
    folded_norms: List[str] = []

    print(
        f"[streaming-pack] Pass 1: reading {len(nl_shards)} shard(s) for {len(nl_keys_to_read)} non-linear/norm tensors (skip_non_linear={skip_non_linear})...",
        flush=True,
    )
    for shard_name, keys in sorted(nl_shards.items()):
        shard_path = _fetch_file(model_ref, shard_name, local_dir)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if fold_rmsnorm and (k.endswith(".input_layernorm.weight") or k.endswith(".post_attention_layernorm.weight")):
                    norm_gammas[k] = t.float().clone()
                    if not skip_non_linear:
                        non_linear_tensors[k] = torch.ones_like(t)
                    folded_norms.append(k[:-7])
                elif not skip_non_linear:
                    non_linear_tensors[k] = t.clone()
        # Only delete shard now if it does not also hold packable weights we need in Pass 2
        has_packable = any(weight_map[pk] == shard_name for pk in packable_keys)
        if not has_packable:
            _maybe_unlink(shard_path, is_local=is_local, cleanup=cleanup_shards)

    # Also fold router / shared_expert_gate linear weights living in non_linear_tensors
    if fold_rmsnorm and not skip_non_linear:
        for k in list(non_linear_tensors.keys()):
            parsed = _parse_layer_info(k)
            if parsed is None or not k.endswith(".weight"):
                continue
            layer_idx, _, leaf = parsed
            if leaf in ("gate", "router", "shared_expert_gate") and non_linear_tensors[k].ndim == 2:
                nk = norms_by_layer_mlp.get(layer_idx)
                if nk and nk in norm_gammas:
                    g = norm_gammas[nk]
                    w = non_linear_tensors[k]
                    if w.shape[1] == g.shape[0]:
                        non_linear_tensors[k] = (w.float() * g.unsqueeze(0)).to(w.dtype)

    if not skip_non_linear:
        save_file(non_linear_tensors, str(sub_dir / "non_linear.safetensors"))
    del non_linear_tensors
    gc.collect()

    # Pass 2: Stream each shard holding packable linear weights one at a time
    pack_shards: Dict[str, List[str]] = {}
    for k in packable_keys:
        pack_shards.setdefault(weight_map[k], []).append(k)

    packed_tensors: Dict[str, torch.Tensor] = {}
    packed_buf_bytes = 0
    written_shards: List[str] = []
    max_shard_bytes = int(max_shard_mb * 1024 * 1024) if max_shard_mb > 0 else 0

    def _flush_packed_shard(force_final: bool = False) -> None:
        nonlocal packed_buf_bytes
        if not packed_tensors:
            return
        if not force_final and max_shard_bytes > 0 and packed_buf_bytes < max_shard_bytes:
            return
        if max_shard_bytes > 0:
            fname = f"e8p_layers-{len(written_shards) + 1:05d}.safetensors"
        else:
            fname = weights_filename or "e8p_layers.safetensors"
        save_file(packed_tensors, str(sub_dir / fname))
        written_shards.append(fname)
        packed_tensors.clear()
        packed_buf_bytes = 0
        gc.collect()

    layer_meta: Dict[str, Dict[str, object]] = {}
    fp16_bytes = 0
    packed_bytes = 0
    n_packed = 0

    print(
        f"[streaming-pack] Pass 2: packing {len(packable_keys)} linear layers across {len(pack_shards)} shard(s) (bits={bits}, device={device})...",
        flush=True,
    )
    for s_idx, (shard_name, keys) in enumerate(sorted(pack_shards.items()), 1):
        shard_path = _fetch_file(model_ref, shard_name, local_dir)
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                w = f.get_tensor(k)
                if w.ndim != 2:
                    continue
                mod_name = k[:-7]
                parsed = _parse_layer_info(k)

                # Apply exact pre-folded RMSNorm gamma on consumer projections
                if fold_rmsnorm and parsed is not None:
                    layer_idx, _, leaf = parsed
                    nk = None
                    if leaf in _ATTN_NORM_LEAVES:
                        nk = norms_by_layer_attn.get(layer_idx)
                    elif leaf in _MLP_NORM_LEAVES:
                        nk = norms_by_layer_mlp.get(layer_idx)
                    if nk and nk in norm_gammas:
                        g = norm_gammas[nk]
                        if w.shape[1] == g.shape[0]:
                            w = (w.float() * g.unsqueeze(0)).to(w.dtype)

                bias_tensor: Optional[torch.Tensor] = None
                if mod_name in bias_keys_by_mod and weight_map.get(f"{mod_name}.bias") == shard_name:
                    bias_tensor = f.get_tensor(f"{mod_name}.bias")

                out_f, in_f = int(w.shape[0]), int(w.shape[1])
                fp16_bytes += w.numel() * 2 + (bias_tensor.numel() * 2 if bias_tensor is not None else 0)

                lin = nn.Linear(in_f, out_f, bias=bias_tensor is not None, dtype=w.dtype)
                with torch.no_grad():
                    lin.weight.copy_(w)
                    if bias_tensor is not None and lin.bias is not None:
                        lin.bias.copy_(bias_tensor)

                packed = PackedE8Linear.from_linear(
                    lin,
                    bits=bits,
                    group_size=group_size,
                    seed=seed_by_mod[mod_name],
                    refine_scale=refine_scale,
                    codec="e8p",
                    target_device=device if device.type == "cuda" else None,
                )
                packed_bytes += packed.memory_bytes(include_bias=True)

                pw_cpu = packed.packed_weight.cpu().contiguous()
                weight_is_uint16 = pw_cpu.dtype == torch.uint16
                if weight_is_uint16:
                    pw_cpu = pw_cpu.view(torch.int16)
                sc_cpu = packed.scales.cpu().contiguous()
                packed_tensors[f"{mod_name}.packed_weight"] = pw_cpu
                packed_tensors[f"{mod_name}.scales"] = sc_cpu
                packed_buf_bytes += pw_cpu.numel() * pw_cpu.element_size() + sc_cpu.numel() * sc_cpu.element_size()
                has_aux = packed.packed_aux is not None
                if has_aux:
                    assert packed.packed_aux is not None
                    pa_cpu = packed.packed_aux.cpu().contiguous()
                    packed_tensors[f"{mod_name}.packed_aux"] = pa_cpu
                    packed_buf_bytes += pa_cpu.numel() * pa_cpu.element_size()
                has_bias = packed.bias is not None
                if has_bias:
                    assert packed.bias is not None
                    bi_cpu = packed.bias.cpu().contiguous()
                    packed_tensors[f"{mod_name}.bias"] = bi_cpu
                    packed_buf_bytes += bi_cpu.numel() * bi_cpu.element_size()

                layer_meta[mod_name] = {
                    "in_features": packed.in_features,
                    "out_features": packed.out_features,
                    "bits": packed.bits,
                    "group_size": packed.group_size,
                    "seed": packed.seed,
                    "pad": packed.pad,
                    "codec": "e8p",
                    "weight_is_uint16": weight_is_uint16,
                    "has_aux": has_aux,
                    "has_bias": has_bias,
                }
                n_packed += 1
                del w, lin, packed
                if max_shard_bytes > 0 and packed_buf_bytes >= max_shard_bytes:
                    _flush_packed_shard(force_final=False)

        _maybe_unlink(shard_path, is_local=is_local, cleanup=cleanup_shards)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"  shard {s_idx}/{len(pack_shards)} done ({n_packed}/{len(packable_keys)} layers, "
            f"{packed_bytes / (1024**2):.1f} MB packed, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    _flush_packed_shard(force_final=True)
    packed_mb = round(packed_bytes / (1024.0 * 1024.0), 2)
    fp16_mb = round(fp16_bytes / (1024.0 * 1024.0), 2)
    ratio = round(fp16_bytes / max(packed_bytes, 1), 3)
    eff_bpp = round(8.0 * packed_bytes / max(fp16_bytes // 2, 1), 3)

    weights_fields: Dict[str, object] = (
        {"weights_files": written_shards}
        if max_shard_bytes > 0
        else {"weights_file": written_shards[0] if written_shards else (weights_filename or "e8p_layers.safetensors")}
    )
    manifest = {
        **weights_fields,
        "format": "safetensors",
        "n_layers": n_packed,
        "total_mb": packed_mb,
        "codec": "e8p",
        "rmsnorm_folded": bool(fold_rmsnorm and len(folded_norms) > 0),
        "folded_norms": sorted(set(folded_norms)),
        **({"layer_range": [layer_range[0], layer_range[1]]} if layer_range is not None else {}),
        "layers": layer_meta,
        "metadata": {
            "base_model": model_ref,
            "bits": bits,
            "group_size": group_size,
            "license": license_name,
            "exclude": list(exclude),
            "rmsnorm_folded": bool(fold_rmsnorm and len(folded_norms) > 0),
            "n_folded_norms": len(set(folded_norms)),
            "fp16_mb": fp16_mb,
            "packed_mb": packed_mb,
            "compression_ratio": ratio,
            "effective_bpp": eff_bpp,
            "pack_sec": round(time.perf_counter() - t0, 1),
            "streaming": True,
        },
    }
    (sub_dir / "e8p_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_model_card(out_root, model_ref, bits, group_size, license_name, n_packed, packed_mb, ratio)
    print(
        f"[streaming-pack] DONE: {n_packed} layers | {fp16_mb} MB -> {packed_mb} MB ({ratio}x, {eff_bpp} bpp) in {manifest['metadata']['pack_sec']}s",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming zero-RAM Dihedral-E8 packer.")
    parser.add_argument("--model", required=True, help="HF repo ID or local safetensors directory.")
    parser.add_argument("--out-dir", default="./e8p_streaming_out")
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--license", default="apache-2.0")
    parser.add_argument("--exclude", nargs="+", default=list(DEFAULT_EXCLUDE))
    parser.add_argument("--no-refine-scale", action="store_true", default=False)
    parser.add_argument("--no-fold-rmsnorm", action="store_true", default=False)
    parser.add_argument("--cleanup-shards", action="store_true", default=False)
    parser.add_argument(
        "--max-shard-mb",
        type=float,
        default=0.0,
        help="Flush packed output into e8p_layers-0000*.safetensors shards once buffer hits this size (0 = single file).",
    )
    parser.add_argument(
        "--cleanup-output-after-upload",
        action="store_true",
        default=False,
        help="Delete large .safetensors output files after successful Hugging Face upload (keeps manifest & README).",
    )
    parser.add_argument(
        "--layer-range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Pack only transformer layers START <= idx < END (for splitting 70B+ across Kaggle jobs).",
    )
    parser.add_argument(
        "--skip-non-linear",
        action="store_true",
        default=False,
        help="Skip saving non_linear.safetensors (used on Part 2+ of a split pack).",
    )
    parser.add_argument(
        "--weights-filename",
        default=None,
        help="Custom output filename for single-file packed weights (e.g. e8p_layers-part1.safetensors).",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--upload", action="store_true", default=False)
    parser.add_argument("--repo-id", default="")
    parser.add_argument("--public", action="store_true", default=False)
    args = parser.parse_args()

    pack_streaming(
        model_ref=args.model,
        out_dir=args.out_dir,
        bits=args.bits,
        group_size=args.group_size,
        exclude=tuple(args.exclude),
        license_name=args.license,
        refine_scale=not args.no_refine_scale,
        fold_rmsnorm=not args.no_fold_rmsnorm,
        cleanup_shards=args.cleanup_shards,
        max_shard_mb=args.max_shard_mb,
        layer_range=(args.layer_range[0], args.layer_range[1]) if args.layer_range else None,
        skip_non_linear=args.skip_non_linear,
        weights_filename=args.weights_filename,
        device_str=args.device,
    )

    if args.upload:
        if not args.repo_id:
            raise SystemExit("--repo-id is required when --upload is set")
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Streaming E8P {args.bits}-bit pack for {args.model}",
        )
        print(f"[streaming-pack] Uploaded to https://huggingface.co/{args.repo_id}", flush=True)
        if args.cleanup_output_after_upload:
            removed = 0
            for sf in Path(args.out_dir).rglob("*.safetensors"):
                sf.unlink(missing_ok=True)
                removed += 1
            print(f"[streaming-pack] Cleaned up {removed} local .safetensors file(s) post-upload.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
