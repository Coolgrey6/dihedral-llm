"""Live 3-Column ZeroGPU Arena (Pass 5): Llama-3.1-8B-Instruct FP16 vs. 3-bit E8P vs. 4-bit E8P.

Architecture (ZeroGPU-safe):
  - Zero `torch.cuda.*` calls at import time.
  - Loads ONE FP16 skeleton (embeddings, norms, lm_head) + extracts its 224 FP16 linear layers on CPU.
  - Downloads pre-packed `e8p_3b_gptq` (preferred if present) / `e8p_3b` (~2.7 GB) and `e8p_4b` (~3.5 GB)
    bundles once from `PACKED_REPO_ID`.
  - Automatically applies Pass 5 Pillar 1 zero-copy QKV + Gate/Up fusion when sibling seeds match
    (-42.9% Triton launches & RHT transforms per decode token).
  - Supports optional Pass 5 Pillar 2 real bit-packed `PackedE8KVCache` (2-bit or 3-bit E8P KIVI)
    on the compressed columns, reporting live KV memory compression alongside weight VRAM & tok/s.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Dict, Optional, Tuple

import torch

try:
    import spaces  # Hugging Face ZeroGPU
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)

    spaces = _DummySpaces()


BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
PACKED_REPO_ID = os.environ.get(
    "PACKED_REPO_ID", "you-are-ok-enough/llama-3.1-8b-dihedral-e8p-packed"
)
HF_TOKEN = os.environ.get("HF_TOKEN") or None

KV_MODES = {
    "FP16 DynamicCache": 16,
    "2-bit PackedE8KVCache (real uint16)": 2,
    "3-bit PackedE8KVCache (real uint16+uint8)": 3,
}

EXAMPLE_PROMPTS = [
    [
        "A baker makes 12 trays of 8 muffins and sells 45 in the morning. "
        "If he packs the remaining muffins into boxes of 7, how many full boxes "
        "and leftover muffins does he have? Show your steps clearly."
    ],
    [
        "Write a clean, concise Python function using NumPy that computes the normalized "
        "in-place Fast Walsh-Hadamard Transform (FWHT) of a length-2^k vector and explain "
        "why it runs in O(n log n) time."
    ],
    [
        "Explain why optimal sphere packing in 8 dimensions reduces rounding error in neural networks."
    ],
    [
        "What is the square root of pi? Show its decimal approximation and briefly explain why it is irrational."
    ],
]


def _format_chat(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def _prepare_maybe_fused_layers(
    model,
    raw_layers: Dict[str, torch.nn.Module],
    target_names: list[str],
) -> Tuple[Dict[str, torch.nn.Module], Dict[str, float]]:
    """Install packed layers on CPU, fuse sibling QKV/MLP when seeds match, and extract swappable map."""
    from dihedral_llm.quant import (
        extract_submodules,
        fuse_packed_transformer_projections,
        install_submodules,
    )

    install_submodules(model, raw_layers, target_device=torch.device("cpu"))
    fstats = fuse_packed_transformer_projections(model)
    swappable = extract_submodules(model, target_names)
    return swappable, fstats


def _run_mode(
    model,
    tokenizer,
    layer_map: Dict[str, torch.nn.Module],
    prompt_str: str,
    max_tokens: int,
    temperature: float,
    device: torch.device,
    kv_bits: int = 16,
) -> Tuple[str, float, float, float, Optional[float]]:
    """Install `layer_map` on `device`, generate once, return (text, vram_mb, tok_s, elapsed_s, kv_ratio)."""
    from dihedral_llm.quant import PackedE8KVCache, install_submodules

    if device.type == "cuda":
        torch.cuda.empty_cache()

    install_submodules(model, layer_map, target_device=device)
    model.to(device)
    vram_mb = (
        torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    enc = tokenizer(prompt_str, return_tensors="pt")
    inputs = {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
    }
    gen_kwargs = {
        "max_new_tokens": int(max_tokens),
        "do_sample": temperature > 0.05,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0.05:
        gen_kwargs["temperature"] = float(temperature)

    kv_cache = None
    if kv_bits in (2, 3):
        kv_cache = PackedE8KVCache(bits=kv_bits, k_group_size=32, sink_tokens=4, center=True)
        gen_kwargs["past_key_values"] = kv_cache
        gen_kwargs["use_cache"] = True

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    kv_ratio = kv_cache.compression_ratio() if kv_cache is not None else None
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    n_new = int(gen_ids.shape[0])
    tok_s = n_new / max(elapsed_s, 1e-6)
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    # Evict swapped layers back to CPU so next mode reports isolated VRAM
    cpu = torch.device("cpu")
    for mod in layer_map.values():
        mod.to(cpu)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return text, vram_mb, tok_s, elapsed_s, kv_ratio


if os.environ.get("DIHEDRAL_LLAMA_ARENA_NO_LOAD") != "1":
    import gradio as gr
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from dihedral_llm.quant import (
        extract_submodules,
        install_submodules,
        load_packed_e8_layers,
    )

    print(f"Loading tokenizer & skeleton for {BASE_MODEL} on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        token=HF_TOKEN,
    ).eval()

    print(f"Downloading pre-packed E8P layers from {PACKED_REPO_ID}...", flush=True)
    bundle_dir = snapshot_download(
        repo_id=PACKED_REPO_ID,
        allow_patterns=["e8p_3b_gptq/*", "e8p_4b_gptq/*", "e8p_3b/*", "e8p_4b/*"],
        token=HF_TOKEN,
    )

    def _pick_bundle(b: int) -> Tuple[str, str]:
        g_dir = os.path.join(bundle_dir, f"e8p_{b}b_gptq")
        if os.path.isdir(g_dir) and any(
            fn.endswith(".safetensors") or fn.endswith(".pt") for fn in os.listdir(g_dir)
        ):
            return g_dir, f"{b}-bit GPTQ-E8P"
        return os.path.join(bundle_dir, f"e8p_{b}b"), f"{b}-bit E8P (RTN)"

    dir_3b, label_3b = _pick_bundle(3)
    dir_4b, label_4b = _pick_bundle(4)

    raw_3b, _ = load_packed_e8_layers(dir_3b, device="cpu")
    raw_4b, _ = load_packed_e8_layers(dir_4b, device="cpu")
    target_names = sorted(raw_3b.keys())
    fp16_layers = extract_submodules(model, target_names)

    e8_3b_layers, f3_stats = _prepare_maybe_fused_layers(model, raw_3b, target_names)
    e8_4b_layers, f4_stats = _prepare_maybe_fused_layers(model, raw_4b, target_names)
    install_submodules(model, fp16_layers, target_device=torch.device("cpu"))
    print(
        f"Ready: {len(target_names)} layers | 3b={label_3b} (fused={int(f3_stats['n_qkv_groups_fused'] + f3_stats['n_mlp_groups_fused'])} groups) | "
        f"4b={label_4b} (fused={int(f4_stats['n_qkv_groups_fused'] + f4_stats['n_mlp_groups_fused'])} groups)",
        flush=True,
    )

    @spaces.GPU(duration=90)
    def compare_llama(prompt: str, max_tokens: int, temperature: float, kv_mode: str):
        if not prompt or not prompt.strip():
            return "", "", "", "Enter a prompt above to compare all three formats."

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        gpu_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        prompt_str = _format_chat(tokenizer, prompt.strip())
        kv_bits = KV_MODES.get(kv_mode, 16)

        try:
            fp_txt, fp_mb, fp_tps, fp_s, _ = _run_mode(
                model, tokenizer, fp16_layers, prompt_str, max_tokens, temperature, device, kv_bits=16
            )
            e3_txt, e3_mb, e3_tps, e3_s, kv3_r = _run_mode(
                model, tokenizer, e8_3b_layers, prompt_str, max_tokens, temperature, device, kv_bits=kv_bits
            )
            e4_txt, e4_mb, e4_tps, e4_s, kv4_r = _run_mode(
                model, tokenizer, e8_4b_layers, prompt_str, max_tokens, temperature, device, kv_bits=kv_bits
            )
        finally:
            model.to("cpu")
            install_submodules(model, fp16_layers, target_device=torch.device("cpu"))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        r3 = fp_mb / max(e3_mb, 1.0)
        r4 = fp_mb / max(e4_mb, 1.0)
        kv3_s = f"{kv3_r:.2f}×" if kv3_r is not None else "1.00× (FP16)"
        kv4_s = f"{kv4_r:.2f}×" if kv4_r is not None else "1.00× (FP16)"
        fused_note = (
            f"Fused QKV+MLP active ({f3_stats['launch_reduction_pct']:.1f}% fewer launches)"
            if f3_stats["launch_reduction_pct"] > 0
            else "Unfused pre-Pass-5 checkpoint"
        )
        telemetry = (
            f"**Live Telemetry ({gpu_label} · {fused_note})**\n"
            f"| Format | Live Alloc VRAM | Weight Ratio | KV Cache Ratio | Speed | Latency |\n"
            f"|---|---:|---:|---:|---:|---:|\n"
            f"| FP16 | {fp_mb:,.1f} MB | 1.00× | 1.00× (FP16) | {fp_tps:.1f} tok/s | {fp_s:.2f}s |\n"
            f"| **{label_3b}** | **{e3_mb:,.1f} MB** | **{r3:.2f}× smaller** | {kv3_s} | {e3_tps:.1f} tok/s | {e3_s:.2f}s |\n"
            f"| **{label_4b}** | **{e4_mb:,.1f} MB** | **{r4:.2f}× smaller** | {kv4_s} | {e4_tps:.1f} tok/s | {e4_s:.2f}s |\n\n"
            f"*Reference Pass 5 dedicated 2× Tesla T4 NVML receipts (`7b43f1c` / `405d59c`):* "
            f"FP16 `2× T4, 15.32 GB, 14.68 tok/s, 8.146 J/tok, 9.072 PPL` · "
            f"3-bit Fused GPTQ-E8P `1× T4, 4.79 GB, 12.92 tok/s, 5.146 J/tok (−36.8%), 9.890 PPL (−81.8% excess PPL)` · "
            f"4-bit Fused GPTQ-E8P `1× T4, 5.58 GB, 12.98 tok/s, 5.102 J/tok (−37.4%), 9.473 RTN PPL` · "
            f"`down_proj` (`4096×14336`) Triton kernel: `0.368 ms` (`1.23×` faster than FP16 cuBLAS)."
        )
        return fp_txt, e3_txt, e4_txt, telemetry

    with gr.Blocks(title="Dihedral-E8 Llama-3.1-8B Live Arena (Pass 5)", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "## Dihedral-E₈ `Llama-3.1-8B-Instruct` Live 3-Column Arena (Pass 5)\n"
            "Real bit-packed 2 KiB L1-resident **`E8P` Triton CUDA kernels** + optional real bit-packed "
            "**`PackedE8KVCache`** running side-by-side against **FP16** on Hugging Face ZeroGPU. "
            "**Built with Meta Llama 3.1.**"
        )
        prompt_box = gr.Textbox(
            label="Prompt",
            placeholder="Ask a math, coding, logic, or general question...",
            lines=3,
        )
        with gr.Row():
            max_tok = gr.Slider(32, 320, value=224, step=16, label="Max new tokens")
            temp = gr.Slider(0.0, 0.8, value=0.0, step=0.05, label="Temperature (0 = greedy)")
            kv_drop = gr.Dropdown(
                choices=list(KV_MODES.keys()),
                value="FP16 DynamicCache",
                label="KV-Cache for E8P columns",
            )
            run_btn = gr.Button("Compare FP16 vs 3-bit vs 4-bit E8P", variant="primary")
        telemetry_md = gr.Markdown("Click a starter example or enter a prompt to see live VRAM, KV ratio, and `tok/s`.")
        with gr.Row():
            fp_out = gr.Textbox(label="FP16 Baseline (15.3 GB · 2× T4)", lines=13)
            e3_out = gr.Textbox(label=f"{label_3b} (4.8 GB · 1× T4 · −36.8% J/tok)", lines=13)
            e4_out = gr.Textbox(label=f"{label_4b} (5.6 GB · 1× T4 · −37.4% J/tok)", lines=13)
        gr.Examples(examples=EXAMPLE_PROMPTS, inputs=[prompt_box])

        run_btn.click(
            compare_llama,
            inputs=[prompt_box, max_tok, temp, kv_drop],
            outputs=[fp_out, e3_out, e4_out, telemetry_md],
        )
        prompt_box.submit(
            compare_llama,
            inputs=[prompt_box, max_tok, temp, kv_drop],
            outputs=[fp_out, e3_out, e4_out, telemetry_md],
        )

    if __name__ == "__main__":
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
else:
    print("DIHEDRAL_LLAMA_ARENA_NO_LOAD=1 — import check OK (model load skipped).")
