#!/usr/bin/env python3
"""Drop-In OpenAI-Compatible Serving CLI for Bit-Packed Dihedral-E8 LLMs.

Zero extra server dependencies (uses Python stdlib `ThreadingHTTPServer`), compatible
with the standard OpenAI Python SDK, curl, lm-eval, and vLLM-style benchmarks:
  - GET  /health               -> live GPU VRAM, quantization config, Triton status
  - GET  /v1/models            -> served model metadata
  - POST /v1/chat/completions  -> standard OpenAI Chat Completions + `dihedral_telemetry`
  - POST /v1/completions       -> standard OpenAI Text Completions + `dihedral_telemetry`

Examples:
  # Serve Llama-3.1-8B on a SINGLE 16 GB T4/L4 GPU with Fused 3-bit E8P + 2-bit PackedE8KVCache:
  python3 scripts/dihedral_serve.py \
    --model meta-llama/Llama-3.1-8B-Instruct --bits 3 --fuse --kv-bits 2 --port 8000

  # Serve from a pre-packed GPTQ-E8P directory (instant startup, zero packing wait):
  python3 scripts/dihedral_serve.py \
    --model meta-llama/Llama-3.1-8B-Instruct --packed-dir /path/to/e8p_3b_gptq --fuse --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
for _p in (_SCRIPT_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dihedral_llm.quant import (
    CUDAGraphE8Decoder,
    PackedE8KVCache,
    cuda_ext_available,
    fuse_packed_transformer_projections,
    install_submodules,
    load_packed_e8_layers,
    pack_model_linear_weights,
    triton_available,
)


class DihedralServingEngine:
    """Thread-safe inference engine wrapping a bit-packed E8P CausalLM + optional PackedE8KVCache."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        model_id: str,
        device: torch.device,
        bits: int,
        kv_bits: int = 16,
        fused_stats: Optional[Dict[str, float]] = None,
        use_cudagraph: bool = False,
        max_cache_len: int = 2048,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.device = device
        self.bits = int(bits)
        self.kv_bits = int(kv_bits)
        self.fused_stats = fused_stats or {}
        self.use_cudagraph = bool(use_cudagraph and device.type == "cuda")
        self._cg_decoder: Optional[CUDAGraphE8Decoder] = (
            CUDAGraphE8Decoder(model, max_batch_size=1, max_cache_len=max_cache_len, device=device)
            if self.use_cudagraph
            else None
        )
        self._lock = threading.Lock()

    def vram_mb(self) -> float:
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated(self.device) / 1048576.0
        return 0.0

    def health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_id,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "triton_available": bool(triton_available()),
            "cuda_ext_available": bool(cuda_ext_available()),
            "cudagraph_enabled": bool(self.use_cudagraph),
            "weight_bits": self.bits,
            "kv_bits": self.kv_bits,
            "vram_allocated_mb": round(self.vram_mb(), 2),
            "fusion": self.fused_stats,
        }

    def format_messages(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "

    @torch.no_grad()
    def generate_text(
        self,
        prompt_text: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        kv_bits_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        eff_kv_bits = self.kv_bits if kv_bits_override is None else int(kv_bits_override)
        with self._lock:
            enc = self.tokenizer(prompt_text, return_tensors="pt")
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            prompt_tokens = int(input_ids.shape[1])

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max(1, int(max_tokens)),
                "do_sample": float(temperature) > 1e-4,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if float(temperature) > 1e-4:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            kv_cache: Optional[PackedE8KVCache] = None
            if eff_kv_bits in (2, 3):
                kv_cache = PackedE8KVCache(bits=eff_kv_bits, k_group_size=32, sink_tokens=4, center=True)
                gen_kwargs["past_key_values"] = kv_cache
                gen_kwargs["use_cache"] = True

            if self._cg_decoder is not None and eff_kv_bits not in (2, 3) and (prompt_tokens + max(1, int(max_tokens)) <= self._cg_decoder.max_cache_len):
                t0 = time.perf_counter()
                out, cg_metrics = self._cg_decoder.generate(
                    input_ids=input_ids,
                    max_new_tokens=max(1, int(max_tokens)),
                    eos_token_id=self.tokenizer.eos_token_id,
                    temperature=float(temperature),
                    top_p=float(top_p),
                )
                elapsed_s = max(time.perf_counter() - t0, 1e-6)
                _ = cg_metrics
            else:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                t0 = time.perf_counter()
                out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elapsed_s = max(time.perf_counter() - t0, 1e-6)

            gen_ids = out[0, prompt_tokens:]
            completion_tokens = int(gen_ids.shape[0])
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            kv_ratio = round(kv_cache.compression_ratio(), 3) if kv_cache is not None else 1.0
            kv_bytes = kv_cache.memory_bytes() if kv_cache is not None else None

        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "telemetry": {
                "elapsed_s": round(elapsed_s, 4),
                "tok_s": round(completion_tokens / elapsed_s, 2),
                "vram_allocated_mb": round(self.vram_mb(), 2),
                "weight_bits": self.bits,
                "kv_bits": eff_kv_bits,
                "kv_compression_ratio": kv_ratio,
                "kv_bytes": kv_bytes,
            },
        }


def make_handler(engine: DihedralServingEngine):
    class OpenAIRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[dihedral-serve] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                self._send_json(200, engine.health_payload())
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "dihedral-llm",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req = json.loads(raw) if raw else {}
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            max_tokens = int(req.get("max_tokens", 256))
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 1.0))
            kv_bits_override = req.get("kv_bits")

            if self.path == "/v1/chat/completions":
                messages = req.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": "`messages` must be a non-empty list"})
                    return
                prompt = engine.format_messages(messages)
                res = engine.generate_text(prompt, max_tokens, temperature, top_p, kv_bits_override)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["text"]},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                        },
                        "dihedral_telemetry": res["telemetry"],
                    },
                )
            elif self.path == "/v1/completions":
                prompt = req.get("prompt", "")
                if not isinstance(prompt, str):
                    self._send_json(400, {"error": "`prompt` must be a string"})
                    return
                res = engine.generate_text(prompt, max_tokens, temperature, top_p, kv_bits_override)
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": engine.model_id,
                        "choices": [{"index": 0, "text": res["text"], "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                        },
                        "dihedral_telemetry": res["telemetry"],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    return OpenAIRequestHandler


def load_engine(args: argparse.Namespace) -> DihedralServingEngine:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        cc_major = torch.cuda.get_device_capability(device)[0]
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(args.model, token=os.environ.get("HF_TOKEN") or None)
        cfg_dt = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
        dtype = torch.bfloat16 if (cc_major >= 8 and cfg_dt in (torch.bfloat16, "bfloat16")) else torch.float16
    else:
        dtype = torch.float32
    token = os.environ.get("HF_TOKEN") or None

    print(f"[dihedral-serve] Loading tokenizer & model {args.model} (device={device})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, low_cpu_mem_usage=True, token=token
    ).eval()

    fused_stats: Dict[str, float] = {}
    if args.packed_dir:
        print(f"[dihedral-serve] Installing pre-packed E8P weights from {args.packed_dir}...", flush=True)
        layers, meta = load_packed_e8_layers(args.packed_dir, device="cpu")
        install_submodules(model, layers, target_device=torch.device("cpu"))
        if args.fuse:
            fused_stats = fuse_packed_transformer_projections(model)
        model.to(device)
        eff_bits = int(meta.get("bits", args.bits))
    elif args.bits in (2, 3, 4):
        print(f"[dihedral-serve] Packing weights on the fly to {args.bits}-bit E8P (fuse={args.fuse})...", flush=True)
        stats = pack_model_linear_weights(
            model,
            bits=args.bits,
            group_size=args.group_size,
            refine_scale=args.refine_scale,
            codec="e8p",
            target_device=device,
            fuse_projections=args.fuse,
            verbose=True,
        )
        fused_stats = {k: v for k, v in stats.items() if "fused" in k or "launch" in k}
        eff_bits = args.bits
    else:
        model.to(device)
        eff_bits = 16

    engine = DihedralServingEngine(
        model=model,
        tokenizer=tokenizer,
        model_id=args.model,
        device=device,
        bits=eff_bits,
        kv_bits=args.kv_bits,
        fused_stats=fused_stats,
        use_cudagraph=args.cudagraph,
        max_cache_len=args.max_cache_len,
    )
    print(f"[dihedral-serve] Ready: {json.dumps(engine.health_payload())}", flush=True)
    return engine


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible serving server for bit-packed Dihedral-E8 LLMs.")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model ID or local path")
    parser.add_argument("--packed-dir", type=str, default="", help="Optional pre-packed E8P directory (skips packing)")
    parser.add_argument("--bits", type=int, choices=[2, 3, 4, 16], default=3)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--refine-scale", action="store_true")
    parser.add_argument("--fuse", action="store_true", default=True, help="Fuse QKV & Gate+Up E8P projections (default on)")
    parser.add_argument("--no-fuse", dest="fuse", action="store_false")
    parser.add_argument("--kv-bits", type=int, choices=[2, 3, 16], default=16, help="Optional PackedE8KVCache bit-width")
    parser.add_argument("--cudagraph", action="store_true", help="Enable CUDA-graph static-cache decode (lowest B=1 latency)")
    parser.add_argument("--max-cache-len", type=int, default=2048, help="StaticCache max sequence length for --cudagraph")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    engine = load_engine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[dihedral-serve] Listening on http://{args.host}:{args.port}/v1/chat/completions", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[dihedral-serve] Shutting down cleanly.")
        server.server_close()


if __name__ == "__main__":
    main()
