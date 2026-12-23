"""Live Side-by-Side Arena: Untouched Qwen2.5-1.5B vs. Param-Matched Control vs. Dihedral-E8 Adapter.

Two adapter-equipped model copies are loaded once. The left column disables adapters
on the E8 copy to produce the exact untouched base output.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces  # Hugging Face ZeroGPU
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _DummySpaces()

ROOT = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(ROOT, "src")):
    sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.adapters import attach_adapters, load_adapter_weights

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
E8_ADAPTER_PATH = os.environ.get("E8_ADAPTER_PATH", os.path.join(ROOT, "e8_adapter.pt"))
CTRL_ADAPTER_PATH = os.environ.get("CTRL_ADAPTER_PATH", os.path.join(ROOT, "control_adapter.pt"))
ADAPTER_RANK = int(os.environ.get("ADAPTER_RANK", "16"))

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Model 1: Dihedral-E8 adapter (left column reuses this copy with adapters disabled)
model_e8 = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16)
adapters_e8 = attach_adapters(model_e8, kind="e8", rank=ADAPTER_RANK, freeze_base=True)
if os.path.exists(E8_ADAPTER_PATH):
    load_adapter_weights(adapters_e8, E8_ADAPTER_PATH, map_location="cpu")
model_e8.eval()

# Model 2: parameter-matched control adapter
model_ctrl = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16)
adapters_ctrl = attach_adapters(model_ctrl, kind="control", rank=ADAPTER_RANK, freeze_base=True)
if os.path.exists(CTRL_ADAPTER_PATH):
    load_adapter_weights(adapters_ctrl, CTRL_ADAPTER_PATH, map_location="cpu")
model_ctrl.eval()


@contextmanager
def disable_adapters(adapters):
    """Temporarily zero the adapter output projections so the model equals the untouched base."""
    saved = {}
    for name, mod in adapters.items():
        saved[name] = mod.up.weight.data.clone()
        mod.up.weight.data.zero_()
    try:
        yield
    finally:
        for name, mod in adapters.items():
            mod.up.weight.data.copy_(saved[name])


def _generate(model, prompt: str, max_tokens: int, temperature: float, device: torch.device) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt")
    inputs = {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
    }
    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        do_sample=temperature > 0.05,
        temperature=max(temperature, 0.05),
        pad_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@spaces.GPU(duration=30)
def compare_chat(prompt: str, max_tokens: int, temperature: float):
    if not prompt.strip():
        return "", "", ""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_e8.to(device)
    model_ctrl.to(device)

    with disable_adapters(adapters_e8):
        base_out = _generate(model_e8, prompt, max_tokens, temperature, device)
    ctrl_out = _generate(model_ctrl, prompt, max_tokens, temperature, device)
    e8_out = _generate(model_e8, prompt, max_tokens, temperature, device)
    return base_out, ctrl_out, e8_out


with gr.Blocks(title="Dihedral-E8 Side-by-Side Arena", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"## Dihedral-E₈ Side-by-Side Arena\n"
        f"Base model: `{BASE_MODEL}` · Left: **Unchanged Base** · Middle: **Param-Matched Control Adapter** · "
        f"Right: **Dihedral-E₈ Adapter** (both adapters: 1,383,452 trainable params)"
    )
    prompt_box = gr.Textbox(
        label="Prompt",
        placeholder="Ask a math word problem or a general question...",
        lines=3,
    )
    with gr.Row():
        max_tok = gr.Slider(32, 512, value=192, step=16, label="Max new tokens")
        temp = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="Temperature (0 = greedy)")
        run_btn = gr.Button("Compare Side-by-Side", variant="primary")
    with gr.Row():
        left_out = gr.Textbox(label="Unchanged Base LLM", lines=12)
        mid_out = gr.Textbox(label="Base + Param-Matched Control Adapter", lines=12)
        right_out = gr.Textbox(label="Base + Dihedral-E₈ Adapter", lines=12)

    run_btn.click(compare_chat, inputs=[prompt_box, max_tok, temp], outputs=[left_out, mid_out, right_out])
    prompt_box.submit(compare_chat, inputs=[prompt_box, max_tok, temp], outputs=[left_out, mid_out, right_out])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
