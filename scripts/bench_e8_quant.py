"""Apples-to-apples benchmark for Fast O(8) E8 Lattice Quantization.

Compares at identical group size (G=64) and identical bit budget:
  - fp16       : unquantized reference
  - scalar     : Gaussian-optimal mid-riser symmetric uniform INT quantization
  - rot_scalar : Randomized Walsh-Hadamard Transform (RHT) + scalar quantization
  - e8         : same RHT + exact O(8) spherical-ball E8 lattice quantization

Modes:
  synthetic : Gaussian N(0,1) & heavy-tailed Student-t(df=3) SQNR / MSE
  adapter   : quantize real spaces/e8_adapter.pt and spaces/control_adapter.pt matrices
  kv        : Qwen2.5 KV-cache quantization on WikiText-2 PPL + GSM8K exact accuracy
  weights   : Qwen2.5 Linear weight quantization on WikiText-2 PPL + GSM8K exact accuracy
  all       : run all four modes
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Sequence

import torch

from dihedral_llm.quant import (
    QuantizedKVCache,
    e8_ball_count,
    e8_ball_kmax,
    quantize_linear_weights,
    quantize_tensor,
)

METHODS = ("scalar", "rot_scalar", "e8")
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _mse(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    return (x.double() - x_hat.double()).pow(2).mean().item()


def _sqnr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = x.double().pow(2).mean().item()
    err = _mse(x, x_hat)
    return 10.0 * math.log10(sig / max(err, 1e-18))


def _extract_number(text: str) -> Optional[float]:
    if "####" in text:
        tail = text.split("####")[-1]
        nums = NUM_RE.findall(tail)
        if nums:
            return float(nums[-1].replace(",", ""))
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        nums = NUM_RE.findall(boxed[-1])
        if nums:
            return float(nums[-1].replace(",", ""))
    after = re.findall(r"answer[^0-9\-]{0,40}(-?\d+(?:,\d{3})*(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if after:
        return float(after[-1].replace(",", ""))
    nums = NUM_RE.findall(text)
    if not nums:
        return None
    return float(nums[-1].replace(",", ""))


def bench_synthetic(
    bits_list: Sequence[int], group_size: int, refine_scale: bool = False
) -> Dict[str, List[dict]]:
    g = torch.Generator().manual_seed(2026)
    n_groups = 2048
    x_gauss = torch.randn(n_groups, group_size, generator=g)
    # Student-t with df=3 (heavy tails simulating LLM activation outliers)
    z = torch.randn(n_groups, group_size, generator=g)
    chi2 = torch.randn(n_groups, group_size, 3, generator=g).pow(2).sum(dim=-1)
    x_heavy = z / torch.sqrt(chi2 / 3.0)
    x_heavy = x_heavy / x_heavy.std()

    results: Dict[str, List[dict]] = {"gaussian": [], "student_t3": []}
    for dist_name, x in (("gaussian", x_gauss), ("student_t3", x_heavy)):
        for b in bits_list:
            row = {
                "bits": b,
                "e8_kmax": e8_ball_kmax(b),
                "e8_codebook_size": e8_ball_count(e8_ball_kmax(b)),
                "max_codebook_size": 1 << (8 * b),
                "refine_scale": refine_scale,
            }
            for m in METHODS:
                xh = quantize_tensor(
                    x, method=m, bits=b, group_size=group_size, seed=0, refine_scale=refine_scale
                )
                row[f"{m}_mse"] = round(_mse(x, xh), 6)
                row[f"{m}_sqnr_db"] = round(_sqnr_db(x, xh), 3)
            row["e8_gain_vs_rot_scalar_db"] = round(row["e8_sqnr_db"] - row["rot_scalar_sqnr_db"], 3)
            row["e8_gain_vs_scalar_db"] = round(row["e8_sqnr_db"] - row["scalar_sqnr_db"], 3)
            results[dist_name].append(row)

    suffix = ", refine_scale=True" if refine_scale else ""
    print("\n## Synthetic Benchmark (group_size=%d%s)" % (group_size, suffix), flush=True)
    for dist_name in ("gaussian", "student_t3"):
        print(f"\n### {dist_name}", flush=True)
        print("| Bits | scalar SQNR | rot_scalar SQNR | E₈ SQNR | Δ vs rot_scalar | Δ vs scalar |", flush=True)
        print("|---:|---:|---:|---:|---:|---:|", flush=True)
        for r in results[dist_name]:
            print(
                f"| {r['bits']} | {r['scalar_sqnr_db']:.2f} dB | {r['rot_scalar_sqnr_db']:.2f} dB | "
                f"**{r['e8_sqnr_db']:.2f} dB** | **{r['e8_gain_vs_rot_scalar_db']:+.2f} dB** | "
                f"{r['e8_gain_vs_scalar_db']:+.2f} dB |",
                flush=True,
            )
    return results


def bench_adapter(bits_list: Sequence[int], group_size: int) -> Dict[str, List[dict]]:
    paths = [
        ("e8_adapter", os.path.join("spaces", "e8_adapter.pt")),
        ("control_adapter", os.path.join("spaces", "control_adapter.pt")),
    ]
    results: Dict[str, List[dict]] = {}
    print("\n## Adapter Weight Compression (group_size=%d, fp16 scale per group)" % group_size)
    for label, path in paths:
        if not os.path.exists(path):
            print(f"Skipping {label}: {path} not found")
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        sd = payload["state_dict"]
        mats = [v.float() for k, v in sd.items() if v.ndim == 2 and v.shape[-1] % group_size == 0]
        n_elems = sum(m.numel() for m in mats)
        raw_fp32_bytes = n_elems * 4
        raw_fp16_bytes = n_elems * 2

        rows = []
        print(f"\n### {label} ({len(mats)} matrices, {n_elems:,} params, fp16={raw_fp16_bytes/1024:.1f} KB)")
        print("| Bits | Est Size | scalar SQNR | rot_scalar SQNR | E₈ SQNR | Δ vs rot_scalar |")
        print("|---:|---:|---:|---:|---:|---:|")
        for b in bits_list:
            # Payload bytes + 2-byte fp16 scale per group
            est_bytes = (n_elems * b) / 8.0 + (n_elems / group_size) * 2.0
            row = {
                "bits": b,
                "n_elems": n_elems,
                "raw_fp32_kb": round(raw_fp32_bytes / 1024.0, 2),
                "raw_fp16_kb": round(raw_fp16_bytes / 1024.0, 2),
                "est_quant_kb": round(est_bytes / 1024.0, 2),
                "effective_bpe": round(est_bytes * 8.0 / n_elems, 3),
            }
            for m in METHODS:
                tot_sig = 0.0
                tot_err = 0.0
                for idx, mat in enumerate(mats):
                    mh = quantize_tensor(mat, method=m, bits=b, group_size=group_size, seed=idx)
                    tot_sig += mat.double().pow(2).sum().item()
                    tot_err += (mat.double() - mh.double()).pow(2).sum().item()
                row[f"{m}_sqnr_db"] = round(10.0 * math.log10(tot_sig / max(tot_err, 1e-18)), 3)
            row["e8_gain_vs_rot_scalar_db"] = round(row["e8_sqnr_db"] - row["rot_scalar_sqnr_db"], 3)
            rows.append(row)
            print(
                f"| {b} | {row['est_quant_kb']:.1f} KB | {row['scalar_sqnr_db']:.2f} dB | "
                f"{row['rot_scalar_sqnr_db']:.2f} dB | **{row['e8_sqnr_db']:.2f} dB** | "
                f"**{row['e8_gain_vs_rot_scalar_db']:+.2f} dB** |"
            )
        results[label] = rows
    return results


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _save_json(out_path: str, payload: Dict[str, object]) -> None:
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_wikitext_chunks(tokenizer, max_tokens: int, seq_len: int) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    ids = ids[: (min(len(ids), max_tokens) // seq_len) * seq_len]
    return ids.view(-1, seq_len)


def _eval_wikitext_ppl(
    model,
    chunks: torch.Tensor,
    device: torch.device,
    kv_method: Optional[str] = None,
    kv_bits: int = 2,
    group_size: int = 128,
    prefill_len: int = 128,
    sink_tokens: int = 4,
    kv_center: bool = True,
    kv_outlier_safe: bool = True,
    k_layout: str = "per_channel",
    k_group_size: int = 32,
) -> float:
    """Compute WikiText-2 PPL. When kv_method is set, caches prefix via QuantizedKVCache."""
    total_nll = 0.0
    total_tok = 0
    with torch.no_grad():
        for chunk in chunks:
            inp = chunk.unsqueeze(0).to(device)
            if kv_method is None:
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = inp[:, 1:].to(logits.device)
                nll = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="sum",
                )
                total_nll += nll.item()
                total_tok += targets.numel()
            else:
                cache = QuantizedKVCache(
                    method=kv_method,
                    bits=kv_bits,
                    group_size=group_size,
                    seed=42,
                    sink_tokens=sink_tokens,
                    center=kv_center,
                    outlier_safe=kv_outlier_safe,
                    k_layout=k_layout,
                    k_group_size=k_group_size,
                )
                if k_layout == "per_channel":
                    p = min(
                        sink_tokens + ((inp.size(1) // 2) // k_group_size) * k_group_size,
                        inp.size(1) - 64,
                    )
                else:
                    p = min(prefill_len, inp.size(1) // 2)
                pre = model(input_ids=inp[:, :p], past_key_values=cache, use_cache=True)
                rest = model(input_ids=inp[:, p:], past_key_values=cache, use_cache=True)
                logits = torch.cat([pre.logits[:, -1:, :], rest.logits[:, :-1, :]], dim=1).float()
                targets = inp[:, p:].to(logits.device)
                nll = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="sum",
                )
                total_nll += nll.item()
                total_tok += targets.numel()
    return math.exp(total_nll / max(total_tok, 1))


def _eval_gsm8k(
    model,
    tokenizer,
    problems: List[dict],
    device: torch.device,
    kv_method: Optional[str] = None,
    kv_bits: int = 2,
    group_size: int = 128,
    max_new_tokens: int = 256,
    batch_size: int = 16,
    tag: str = "",
    sink_tokens: int = 4,
    kv_center: bool = True,
    kv_outlier_safe: bool = True,
    k_layout: str = "per_channel",
    k_group_size: int = 32,
) -> Optional[float]:
    if not problems:
        return None
    correct = 0
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    gen_cfg = getattr(model, "generation_config", None)
    saved_sampling = {}
    if gen_cfg is not None:
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                saved_sampling[attr] = getattr(gen_cfg, attr)
                setattr(gen_cfg, attr, None)
    n_batches = (len(problems) + batch_size - 1) // batch_size
    try:
        with torch.no_grad():
            for b_idx, start in enumerate(range(0, len(problems), batch_size), 1):
                bt0 = time.time()
                batch = problems[start : start + batch_size]
                texts = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": p["question"] + "\nPlease show your reasoning and end with the final number."}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for p in batch
                ]
                enc = tokenizer(texts, return_tensors="pt", padding=True)
                inp = {k: v.to(device) for k, v in enc.items()}
                prompt_len = inp["input_ids"].shape[1]
                gen_kwargs = dict(
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                if kv_method is not None:
                    gen_kwargs["past_key_values"] = QuantizedKVCache(
                        method=kv_method,
                        bits=kv_bits,
                        group_size=group_size,
                        seed=42,
                        sink_tokens=sink_tokens,
                        center=kv_center,
                        outlier_safe=kv_outlier_safe,
                        k_layout=k_layout,
                        k_group_size=k_group_size,
                    )
                out = model.generate(**inp, **gen_kwargs)
                for i, prob in enumerate(batch):
                    gen_text = tokenizer.decode(out[i, prompt_len:], skip_special_tokens=True)
                    pred = _extract_number(gen_text)
                    gold = _extract_number(prob["answer"])
                    if pred is not None and gold is not None and abs(pred - gold) < 1e-4:
                        correct += 1
                print(
                    f"  [{_ts()}] {tag} GSM8K batch {b_idx}/{n_batches} done in {time.time() - bt0:.1f}s "
                    f"(running {correct}/{start + len(batch)})",
                    flush=True,
                )
    finally:
        tokenizer.padding_side = orig_padding_side
        if gen_cfg is not None:
            for attr, val in saved_sampling.items():
                setattr(gen_cfg, attr, val)
    return 100.0 * correct / len(problems)


def _fmt_acc(acc: Optional[float]) -> str:
    return "—" if acc is None else f"{acc:.1f}%"


def bench_kv(
    model,
    tokenizer,
    chunks: torch.Tensor,
    gsm_probs: List[dict],
    device: torch.device,
    bits_list: Sequence[int],
    group_size: int = 128,
    batch_size: int = 16,
    sink_tokens: int = 4,
    kv_center: bool = True,
    kv_outlier_safe: bool = True,
    k_layout: str = "per_channel",
    k_group_size: int = 32,
    max_ppl_for_gsm8k: float = 100.0,
    out_path: Optional[str] = None,
    payload: Optional[Dict[str, object]] = None,
    target_dict: Optional[Dict[str, object]] = None,
) -> List[dict]:
    print(
        "\n## [%s] KV-Cache Quantization (layout=%s, k_group=%d, v_group=%d, sink=%d, center=%s, outlier_safe=%s)"
        % (_ts(), k_layout, k_group_size, group_size, sink_tokens, kv_center, kv_outlier_safe),
        flush=True,
    )
    rows: List[dict] = []
    dest = target_dict if target_dict is not None else payload
    if dest is not None:
        dest["kv"] = rows

    # Pass 1: Fast WikiText-2 PPL table first so numbers appear immediately
    print("\n### KV-Cache WikiText-2 PPL", flush=True)
    print("| Bits | Method | WikiText-2 PPL | Time |", flush=True)
    print("|---:|---|---:|---:|", flush=True)
    configs = [(16, "fp16")] + [(b, m) for b in bits_list for m in METHODS]
    row_by_key: Dict[tuple, dict] = {}
    for b, m in configs:
        t0 = time.time()
        ppl = _eval_wikitext_ppl(
            model, chunks, device, kv_method=m, kv_bits=b, group_size=group_size,
            sink_tokens=sink_tokens, kv_center=kv_center, kv_outlier_safe=kv_outlier_safe,
            k_layout=k_layout, k_group_size=k_group_size,
        )
        dt = time.time() - t0
        r = {
            "bits": b,
            "method": m,
            "wikitext2_ppl": round(ppl, 4),
            "gsm8k_acc": None,
            "ppl_sec": round(dt, 1),
        }
        rows.append(r)
        row_by_key[(b, m)] = r
        print(f"| {b} | {m} | {ppl:.3f} | {dt:.1f}s |", flush=True)
        if out_path and payload is not None:
            _save_json(out_path, payload)

    # Pass 2: Batched GSM8K accuracy (if enabled)
    if gsm_probs:
        print("\n### KV-Cache GSM8K Acc (n=%d)" % len(gsm_probs), flush=True)
        for b, m in configs:
            r = row_by_key[(b, m)]
            if max_ppl_for_gsm8k > 0 and r["wikitext2_ppl"] > max_ppl_for_gsm8k:
                r["skipped_high_ppl"] = True
                print(
                    f"=> [{_ts()}] kv {b}b {m}: skipped GSM8K (PPL={r['wikitext2_ppl']:.1f} > {max_ppl_for_gsm8k:.0f})",
                    flush=True,
                )
                if out_path and payload is not None:
                    _save_json(out_path, payload)
                continue
            t0 = time.time()
            acc = _eval_gsm8k(
                model, tokenizer, gsm_probs, device,
                kv_method=m, kv_bits=b, group_size=group_size,
                batch_size=batch_size, tag=f"kv {m} {b}b",
                sink_tokens=sink_tokens, kv_center=kv_center, kv_outlier_safe=kv_outlier_safe,
                k_layout=k_layout, k_group_size=k_group_size,
            )
            dt = time.time() - t0
            r["gsm8k_acc"] = None if acc is None else round(acc, 2)
            r["gsm8k_sec"] = round(dt, 1)
            print(f"=> [{_ts()}] kv {b}b {m}: PPL={r['wikitext2_ppl']:.3f} GSM8K={_fmt_acc(acc)} ({dt:.1f}s)", flush=True)
            if out_path and payload is not None:
                _save_json(out_path, payload)
    return rows


def bench_weights(
    model,
    tokenizer,
    chunks: torch.Tensor,
    gsm_probs: List[dict],
    device: torch.device,
    bits_list: Sequence[int],
    group_size: int = 64,
    batch_size: int = 16,
    refine_scale: bool = False,
    max_ppl_for_gsm8k: float = 100.0,
    out_path: Optional[str] = None,
    payload: Optional[Dict[str, object]] = None,
    target_dict: Optional[Dict[str, object]] = None,
) -> List[dict]:
    print(
        "\n## [%s] Linear Weight Quantization (group_size=%d, refine_scale=%s)"
        % (_ts(), group_size, refine_scale),
        flush=True,
    )
    rows: List[dict] = []
    dest = target_dict if target_dict is not None else payload
    if dest is not None:
        dest["weights"] = rows

    # Back up only eligible nn.Linear weights on CPU so sharded 2-GPU models restore in-place safely
    linear_backup = {
        name: mod.weight.data.detach().cpu().clone()
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] != "lm_head"
    }

    def restore():
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and name in linear_backup:
                    mod.weight.data.copy_(linear_backup[name].to(mod.weight.device))

    configs = [(16, "fp16")] + [(b, m) for b in bits_list for m in METHODS]
    row_by_key: Dict[tuple, dict] = {}

    # Pass 1: Fast WikiText-2 PPL table first
    print("\n### Weights WikiText-2 PPL", flush=True)
    print("| Bits | Method | WikiText-2 PPL | Time |", flush=True)
    print("|---:|---|---:|---:|", flush=True)
    for b, m in configs:
        if m != "fp16":
            restore()
        t0 = time.time()
        n_layers, n_params = quantize_linear_weights(
            model, method=m, bits=b, group_size=group_size, refine_scale=refine_scale,
        )
        ppl = _eval_wikitext_ppl(model, chunks, device, kv_method=None)
        dt = time.time() - t0
        r = {
            "bits": b,
            "method": m,
            "wikitext2_ppl": round(ppl, 4),
            "gsm8k_acc": None,
            "n_layers": n_layers,
            "n_params": n_params,
            "refine_scale": refine_scale,
            "ppl_sec": round(dt, 1),
        }
        rows.append(r)
        row_by_key[(b, m)] = r
        print(f"| {b} | {m} | {ppl:.3f} | {dt:.1f}s |", flush=True)
        if out_path and payload is not None:
            _save_json(out_path, payload)

    # Pass 2: Batched GSM8K accuracy (if enabled)
    if gsm_probs:
        print("\n### Weights GSM8K Acc (n=%d)" % len(gsm_probs), flush=True)
        for b, m in configs:
            r = row_by_key[(b, m)]
            if max_ppl_for_gsm8k > 0 and r["wikitext2_ppl"] > max_ppl_for_gsm8k:
                r["skipped_high_ppl"] = True
                print(
                    f"=> [{_ts()}] w {b}b {m}: skipped GSM8K (PPL={r['wikitext2_ppl']:.1f} > {max_ppl_for_gsm8k:.0f})",
                    flush=True,
                )
                if out_path and payload is not None:
                    _save_json(out_path, payload)
                continue
            restore()
            t0 = time.time()
            quantize_linear_weights(
                model, method=m, bits=b, group_size=group_size, refine_scale=refine_scale,
            )
            acc = _eval_gsm8k(
                model, tokenizer, gsm_probs, device,
                kv_method=None, batch_size=batch_size, tag=f"w {m} {b}b",
            )
            dt = time.time() - t0
            r["gsm8k_acc"] = None if acc is None else round(acc, 2)
            r["gsm8k_sec"] = round(dt, 1)
            print(f"=> [{_ts()}] w {b}b {m}: PPL={r['wikitext2_ppl']:.3f} GSM8K={_fmt_acc(acc)} ({dt:.1f}s)", flush=True)
            if out_path and payload is not None:
                _save_json(out_path, payload)
    restore()
    return rows


def main() -> None:
    import gc

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", nargs="+", default=["synthetic", "adapter"],
                        choices=["synthetic", "adapter", "kv", "weights", "all"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Optional list of models to benchmark sequentially (saves under payload['models'])")
    parser.add_argument("--bits", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--kv-group-size", type=int, default=128)
    parser.add_argument("--kv-layout", choices=["per_channel", "per_token"], default="per_channel",
                        help="KV cache Key layout ('per_channel'=KIVI default, 'per_token'=legacy)")
    parser.add_argument("--k-group-size", type=int, default=32,
                        help="Token block size for KIVI per-channel Key quantization")
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--kv-no-center", action="store_true")
    parser.add_argument("--kv-no-outlier-safe", action="store_true")
    parser.add_argument("--refine-scale", action="store_true",
                        help="Use 6-point per-group MSE scale refinement (same grid for scalar, rot_scalar, e8)")
    parser.add_argument("--max-ppl-for-gsm8k", type=float, default=100.0,
                        help="Skip slow GSM8K eval when WikiText-2 PPL exceeds this threshold (<=0 disables)")
    parser.add_argument("--wikitext-tokens", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--gsm8k-n", type=int, default=50)
    parser.add_argument("--skip-gsm8k", action="store_true", help="only run fast WikiText-2 PPL evals")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device-map", choices=["single", "auto"], default="auto",
                        help="Use 'auto' to shard 7B/8B models across multiple GPUs without OOM")
    parser.add_argument("--out", default="artifacts/e8_quant_results.json")
    args = parser.parse_args()

    modes = set(args.mode)
    if "all" in modes:
        modes = {"synthetic", "adapter", "kv", "weights"}

    model_list = args.models if args.models else [args.model]
    payload: Dict[str, object] = {
        "model": args.model if not args.models else model_list,
        "bits": args.bits,
        "group_size": args.group_size,
        "kv_group_size": args.kv_group_size,
        "kv_layout": args.kv_layout,
        "k_group_size": args.k_group_size,
        "sink_tokens": args.sink_tokens,
        "kv_center": not args.kv_no_center,
        "kv_outlier_safe": not args.kv_no_outlier_safe,
        "refine_scale": args.refine_scale,
        "max_ppl_for_gsm8k": args.max_ppl_for_gsm8k,
        "batch_size": args.batch_size,
        "gsm8k_n": 0 if args.skip_gsm8k else args.gsm8k_n,
    }

    if "synthetic" in modes:
        payload["synthetic"] = bench_synthetic(args.bits, args.group_size, refine_scale=args.refine_scale)
        _save_json(args.out, payload)
    if "adapter" in modes:
        payload["adapter"] = bench_adapter([b for b in args.bits if b >= 2], args.group_size)
        _save_json(args.out, payload)

    if "kv" in modes or "weights" in modes:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = _pick_device()
        llm_bits = [b for b in args.bits if b >= 2]
        gsm_probs: List[dict] = []
        if not args.skip_gsm8k and args.gsm8k_n > 0:
            print(f"[{_ts()}] Loading openai/gsm8k (first {args.gsm8k_n} test problems)...", flush=True)
            gsm_probs = list(load_dataset("openai/gsm8k", "main", split="test").select(range(args.gsm8k_n)))

        for model_id in model_list:
            use_auto_map = (
                device.type == "cuda"
                and args.device_map == "auto"
                and torch.cuda.device_count() > 1
            )
            print(
                f"\n[{_ts()}] Loading model {model_id} "
                f"({'device_map=auto across ' + str(torch.cuda.device_count()) + ' GPUs' if use_auto_map else 'on ' + str(device)}) (fp16)...",
                flush=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            if use_auto_map:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).to(device)
            model.eval()
            input_device = next(model.parameters()).device

            print(f"[{_ts()}] Loading Salesforce/wikitext (wikitext-2-raw-v1 test)...", flush=True)
            chunks = _load_wikitext_chunks(tokenizer, args.wikitext_tokens, args.seq_len)
            print(f"[{_ts()}] Loaded {chunks.shape[0]} chunks of length {chunks.shape[1]}", flush=True)

            if args.models:
                models_bucket = payload.setdefault("models", {})
                assert isinstance(models_bucket, dict)
                target_dict = models_bucket.setdefault(model_id, {})
            else:
                target_dict = payload

            if "weights" in modes:
                bench_weights(
                    model, tokenizer, chunks, gsm_probs, input_device, llm_bits, args.group_size,
                    batch_size=args.batch_size,
                    refine_scale=args.refine_scale,
                    max_ppl_for_gsm8k=args.max_ppl_for_gsm8k,
                    out_path=args.out,
                    payload=payload,
                    target_dict=target_dict,
                )
            if "kv" in modes:
                bench_kv(
                    model, tokenizer, chunks, gsm_probs, input_device, llm_bits, args.kv_group_size,
                    batch_size=args.batch_size,
                    sink_tokens=args.sink_tokens,
                    kv_center=not args.kv_no_center,
                    kv_outlier_safe=not args.kv_no_outlier_safe,
                    k_layout=args.kv_layout,
                    k_group_size=args.k_group_size,
                    max_ppl_for_gsm8k=args.max_ppl_for_gsm8k,
                    out_path=args.out,
                    payload=payload,
                    target_dict=target_dict,
                )

            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _save_json(args.out, payload)
    print(f"\n[{_ts()}] Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
