"""Live Side-by-Side Arena: Untouched Qwen2.5-1.5B vs. Param-Matched Control vs. Dihedral-E8 Adapter.

A single frozen copy of the base model is loaded once with both lightweight adapters
(~5.5 MB each) attached behind a mode switch: base, control, or e8.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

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

from dihedral_llm.adapters.e8_adapter import (
    DihedralE8AdapterLayer,
    _ParamMatchedControlLayer,
    _find_decoder_layers,
    _infer_d_model,
    load_adapter_weights,
)
from dihedral_llm.models.geometry_modules import GeometryBuffers, LadderBuffers

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
E8_ADAPTER_PATH = os.environ.get("E8_ADAPTER_PATH", os.path.join(ROOT, "e8_adapter.pt"))
CTRL_ADAPTER_PATH = os.environ.get("CTRL_ADAPTER_PATH", os.path.join(ROOT, "control_adapter.pt"))
ADAPTER_RANK = int(os.environ.get("ADAPTER_RANK", "16"))


class _SwitchableAdaptedBlock(nn.Module):
    """Wraps a frozen decoder block with both E8 and control adapters behind a mode flag."""

    def __init__(self, block: nn.Module, e8_adapter: nn.Module, ctrl_adapter: nn.Module) -> None:
        super().__init__()
        self.block = block
        self.e8_adapter = e8_adapter
        self.ctrl_adapter = ctrl_adapter
        self.mode = "base"

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.block, name)

    def _apply_adapter(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.mode == "base":
            return hidden
        if self.mode == "control":
            return self.ctrl_adapter(hidden)
        if self.mode == "e8":
            return self.e8_adapter(hidden)
        raise ValueError(f"Unknown adapter mode: {self.mode!r}")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.block(*args, **kwargs)
        if isinstance(out, tuple):
            return (self._apply_adapter(out[0]),) + out[1:]
        return self._apply_adapter(out)


def attach_dual_adapters(
    model: nn.Module,
    rank: int = 16,
    e8_path: Optional[str] = None,
    ctrl_path: Optional[str] = None,
) -> Tuple[List[_SwitchableAdaptedBlock], nn.ModuleDict, nn.ModuleDict]:
    """Freeze base model and attach both E8 and control adapters to each decoder block."""
    for p in model.parameters():
        p.requires_grad = False

    layers = _find_decoder_layers(model)
    d_model = _infer_d_model(model)
    device = next(model.parameters()).device

    geom = GeometryBuffers()
    ladder = LadderBuffers()

    wrappers: List[_SwitchableAdaptedBlock] = []
    e8_map: Dict[str, nn.Module] = {}
    ctrl_map: Dict[str, nn.Module] = {}
    for idx in range(len(layers)):
        e8_adp = DihedralE8AdapterLayer(d_model, rank, idx, geom, ladder).to(
            device=device, dtype=torch.float32
        )
        ctrl_adp = _ParamMatchedControlLayer(d_model, rank).to(
            device=device, dtype=torch.float32
        )
        wrapper = _SwitchableAdaptedBlock(layers[idx], e8_adp, ctrl_adp)
        layers[idx] = wrapper
        wrappers.append(wrapper)
        e8_map[str(idx)] = e8_adp
        ctrl_map[str(idx)] = ctrl_adp

    adapters_e8 = nn.ModuleDict(e8_map)
    adapters_ctrl = nn.ModuleDict(ctrl_map)
    if e8_path and os.path.exists(e8_path):
        load_adapter_weights(adapters_e8, e8_path, map_location="cpu")
    if ctrl_path and os.path.exists(ctrl_path):
        load_adapter_weights(adapters_ctrl, ctrl_path, map_location="cpu")
    return wrappers, adapters_e8, adapters_ctrl


@contextmanager
def adapter_mode(wrappers: List[_SwitchableAdaptedBlock], mode: str):
    """Switch all wrapped decoder blocks to 'base', 'control', or 'e8', restoring 'base' on exit."""
    if mode not in ("base", "control", "e8"):
        raise ValueError(f"Unknown adapter mode: {mode!r}")
    for w in wrappers:
        w.mode = mode
    try:
        yield
    finally:
        for w in wrappers:
            w.mode = "base"


def _generate(model, tokenizer, prompt: str, max_tokens: int, temperature: float, device: torch.device) -> str:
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


if os.environ.get("DIHEDRAL_ARENA_NO_LOAD") != "1":
    import gradio as gr
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Single frozen base model copy with both adapters swapped in place
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16)
    wrappers, adapters_e8, adapters_ctrl = attach_dual_adapters(
        model,
        rank=ADAPTER_RANK,
        e8_path=E8_ADAPTER_PATH,
        ctrl_path=CTRL_ADAPTER_PATH,
    )
    model.eval()

    @spaces.GPU(duration=30)
    def compare_chat(prompt: str, max_tokens: int, temperature: float):
        if not prompt.strip():
            return "", "", ""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        with adapter_mode(wrappers, "base"):
            base_out = _generate(model, tokenizer, prompt, max_tokens, temperature, device)
        with adapter_mode(wrappers, "control"):
            ctrl_out = _generate(model, tokenizer, prompt, max_tokens, temperature, device)
        with adapter_mode(wrappers, "e8"):
            e8_out = _generate(model, tokenizer, prompt, max_tokens, temperature, device)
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
