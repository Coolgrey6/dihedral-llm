"""Live 3-Column ZeroGPU Arena: Llama-3.1-8B-Instruct FP16 vs. 3-bit E8P vs. 4-bit E8P.

Architecture (ZeroGPU-safe):
  - Zero `torch.cuda.*` calls at import time.
  - Loads ONE FP16 skeleton (embeddings, norms, lm_head) + extracts its 224 FP16 linear layers on CPU.
  - Downloads pre-packed `e8p_3b` (~2.8 GB) and `e8p_4b` (~3.6 GB) bundles once from `PACKED_REPO_ID`.
  - Inside `@spaces.GPU`, swaps each layer set onto `cuda:0` in isolation, generates with real
    fused Triton CUDA `E8P` kernels, measures live VRAM & tok/s, and returns layers to CPU cleanly.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Dict, Tuple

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
        "You have three opaque boxes labeled 'Apples', 'Oranges', and 'Mixed'. Every single label "
        "is wrong. You may draw just one fruit from one box. Which box do you pick from, and how "
        "do you relabel all three boxes?"
    ],
]


def _format_chat(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def _run_mode(
    model,
    tokenizer,
    layer_map: Dict[str, torch.nn.Module],
    prompt_str: str,
    max_tokens: int,
    temperature: float,
    device: torch.device,
) -> Tuple[str, float, float, float]:
    """Install `layer_map` on `device`, generate once, return (text, vram_mb, tok_s, elapsed_s)."""
    from dihedral_llm.quant import install_submodules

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

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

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
    return text, vram_mb, tok_s, elapsed_s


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
        allow_patterns=["e8p_3b/*", "e8p_4b/*"],
        token=HF_TOKEN,
    )
    e8_3b_layers, _ = load_packed_e8_layers(os.path.join(bundle_dir, "e8p_3b"), device="cpu")
    e8_4b_layers, _ = load_packed_e8_layers(os.path.join(bundle_dir, "e8p_4b"), device="cpu")
    target_names = sorted(e8_3b_layers.keys())
    fp16_layers = extract_submodules(model, target_names)
    print(f"Ready: {len(target_names)} swappable linear layers loaded on CPU.", flush=True)

    @spaces.GPU(duration=90)
    def compare_llama(prompt: str, max_tokens: int, temperature: float):
        if not prompt or not prompt.strip():
            return "", "", "", "Enter a prompt above to compare all three formats."

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        gpu_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        prompt_str = _format_chat(tokenizer, prompt.strip())

        try:
            fp_txt, fp_mb, fp_tps, fp_s = _run_mode(
                model, tokenizer, fp16_layers, prompt_str, max_tokens, temperature, device
            )
            e3_txt, e3_mb, e3_tps, e3_s = _run_mode(
                model, tokenizer, e8_3b_layers, prompt_str, max_tokens, temperature, device
            )
            e4_txt, e4_mb, e4_tps, e4_s = _run_mode(
                model, tokenizer, e8_4b_layers, prompt_str, max_tokens, temperature, device
            )
        finally:
            model.to("cpu")
            install_submodules(model, fp16_layers, target_device=torch.device("cpu"))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        r3 = fp_mb / max(e3_mb, 1.0)
        r4 = fp_mb / max(e4_mb, 1.0)
        telemetry = (
            f"**Live Telemetry ({gpu_label})**\n"
            f"| Format | Live Alloc VRAM | Ratio | Speed | Latency |\n"
            f"|---|---:|---:|---:|---:|\n"
            f"| FP16 | {fp_mb:,.1f} MB | 1.00× | {fp_tps:.1f} tok/s | {fp_s:.2f}s |\n"
            f"| **3-bit E8P** | **{e3_mb:,.1f} MB** | **{r3:.2f}× smaller** | {e3_tps:.1f} tok/s | {e3_s:.2f}s |\n"
            f"| **4-bit E8P** | **{e4_mb:,.1f} MB** | **{r4:.2f}× smaller** | {e4_tps:.1f} tok/s | {e4_s:.2f}s |\n\n"
            f"*Reference dedicated 2× T4 NVML receipts (commit `540c781`/`2ac83fb`):* "
            f"FP16 `2× T4, 15.32 GB, 8.374 J/tok, 9.072 PPL` · "
            f"3-bit E8P `1× T4, 4.78 GB, 7.303 J/tok (−12.8%), 11.416 PPL (−47.9%)` · "
            f"4-bit E8P `1× T4, 5.59 GB, 7.693 J/tok (−8.1%), 9.473 PPL (−43.5%)`."
        )
        return fp_txt, e3_txt, e4_txt, telemetry

    with gr.Blocks(title="Dihedral-E8 Llama-3.1-8B Live Arena", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "## Dihedral-E₈ `Llama-3.1-8B-Instruct` Live 3-Column Arena\n"
            "Real bit-packed 2 KiB L1-resident **`E8P` Triton CUDA kernels** running side-by-side against **FP16** "
            "on Hugging Face ZeroGPU. Zero calibration data, zero training.\n\n"
            "> *Honest note:* Zero-calibration 4-bit `E8P` matches FP16 fluency across 6/6 tested prompts; "
            "zero-calibration 3-bit `E8P` can occasionally trigger Llama-3.1 chat-template false refusals on certain "
            "prompts (pointing to Hessian calibration `GPTQ/AWQ + E₈` as next for 3-bit chat). **Built with Meta Llama 3.1.**"
        )
        prompt_box = gr.Textbox(
            label="Prompt",
            placeholder="Ask a math, coding, logic, or general question...",
            lines=3,
        )
        with gr.Row():
            max_tok = gr.Slider(32, 256, value=160, step=16, label="Max new tokens")
            temp = gr.Slider(0.0, 0.8, value=0.0, step=0.05, label="Temperature (0 = greedy)")
            run_btn = gr.Button("Compare FP16 vs 3-bit vs 4-bit E8P", variant="primary")
        telemetry_md = gr.Markdown("Click a starter example or enter a prompt to see live VRAM and `tok/s`.")
        with gr.Row():
            fp_out = gr.Textbox(label="FP16 Baseline (15.3 GB on T4)", lines=13)
            e3_out = gr.Textbox(label="3-bit E8P (4.8 GB on T4 · −12.8% J/tok)", lines=13)
            e4_out = gr.Textbox(label="4-bit E8P (5.6 GB on T4 · −8.1% J/tok)", lines=13)
        gr.Examples(examples=EXAMPLE_PROMPTS, inputs=[prompt_box])

        run_btn.click(
            compare_llama,
            inputs=[prompt_box, max_tok, temp],
            outputs=[fp_out, e3_out, e4_out, telemetry_md],
        )
        prompt_box.submit(
            compare_llama,
            inputs=[prompt_box, max_tok, temp],
            outputs=[fp_out, e3_out, e4_out, telemetry_md],
        )

    if __name__ == "__main__":
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
else:
    print("DIHEDRAL_LLAMA_ARENA_NO_LOAD=1 — import check OK (model load skipped).")
