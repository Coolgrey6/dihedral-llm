#!/usr/bin/env python3
"""Production Drop-In OpenAI-Compatible Serving Server for Bit-Packed Dihedral-E8 LLMs.

Compatible with the official OpenAI Python/Node SDK, Cursor, Continue.dev, Zapier, n8n,
GreenAIHosting.com gateway, and curl:
  - GET  /health               -> live GPU VRAM, NVML Watts, quantization & readiness status
  - GET  /v1/models            -> served model metadata & aliases (Bearer auth when enabled)
  - GET  /v1/metrics           -> cumulative token, NVML Watt, J/tok, kWh & CO2 telemetry
  - POST /v1/chat/completions  -> OpenAI Chat Completions (stream=false AND SSE stream=true)
  - POST /v1/completions       -> OpenAI Text Completions (stream=false AND SSE stream=true)

Examples:
  # Fast-boot Llama-3.3-70B from a private pre-packed HF repo (skips 140 GB FP16 download):
  VLLM_API_KEY=secret DIHEDRAL_PACKED_REPO=you-are-ok-enough/Llama-3.3-70B-Dihedral-E8P \\
  python3 scripts/dihedral_serve.py \\
    --model meta-llama/Llama-3.3-70B-Instruct --bits 4 --fuse --cudagraph --port 8000

  # Serve from a local pre-packed GPTQ-E8P directory:
  python3 scripts/dihedral_serve.py \\
    --model meta-llama/Llama-3.1-8B-Instruct --packed-dir /path/to/e8p_3b_gptq --fuse --port 8000
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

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
    load_packed_causal_lm,
    pack_model_linear_weights,
    triton_available,
)

# Verified Pass 7 FP16 2x A100 baseline energy per token (for live delta kWh / CO2 savings)
FP16_BASELINE_J_PER_TOKEN = 48.501
US_GRID_KG_CO2_PER_KWH = 0.386


class NVMLPowerMonitor:
    """Lightweight optional NVIDIA NVML power reader (degrades cleanly to None on CPU)."""

    def __init__(self, device_index: int = 0) -> None:
        self._handle: Any = None
        self._pynvml: Any = None
        if not torch.cuda.is_available():
            return
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(int(device_index))
            self._pynvml = pynvml
        except Exception:
            self._handle = None
            self._pynvml = None

    @property
    def available(self) -> bool:
        return self._handle is not None

    def read_watts(self) -> Optional[float]:
        if self._handle is None or self._pynvml is None:
            return None
        try:
            mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
            return round(float(mw) / 1000.0, 2)
        except Exception:
            return None


class _RequestPowerSampler:
    """Samples GPU Watts in a background thread during a single inference request."""

    def __init__(self, monitor: NVMLPowerMonitor, interval_s: float = 0.1) -> None:
        self._monitor = monitor
        self._interval_s = interval_s
        self._samples: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self._monitor.available:
            return
        w0 = self._monitor.read_watts()
        if w0 is not None:
            self._samples.append(w0)

        def _loop() -> None:
            while not self._stop.wait(self._interval_s):
                w = self._monitor.read_watts()
                if w is not None:
                    self._samples.append(w)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> Optional[float]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
        w_end = self._monitor.read_watts()
        if w_end is not None:
            self._samples.append(w_end)
        if not self._samples:
            return None
        return round(sum(self._samples) / len(self._samples), 2)


def _collect_stop_token_ids(tokenizer: Any, model: torch.nn.Module) -> List[int]:
    ids: Set[int] = set()
    for src in (
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            ids.add(int(src))
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    ids.add(int(x))
    # Llama-3 / Llama-3.3 chat turn stop token
    for special in ("<|eot_id|>", "<|eom_id|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
                ids.add(int(tid))
        except Exception:
            pass
    return sorted(ids)


class DihedralServingEngine:
    """Thread-safe inference engine wrapping a bit-packed E8P CausalLM + optional CUDA-Graph."""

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
        max_cache_len: int = 4096,
        model_aliases: Optional[Sequence[str]] = None,
        non_linear_source: str = "full_base",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.model_aliases = list(dict.fromkeys([model_id, *(model_aliases or ())]))
        self.device = device
        self.bits = int(bits)
        self.kv_bits = int(kv_bits)
        self.fused_stats = fused_stats or {}
        self.non_linear_source = non_linear_source
        self.use_cudagraph = bool(use_cudagraph and device.type == "cuda")
        self.stop_token_ids = _collect_stop_token_ids(tokenizer, model)
        self._cg_decoder: Optional[CUDAGraphE8Decoder] = (
            CUDAGraphE8Decoder(model, max_batch_size=1, max_cache_len=max_cache_len, device=device)
            if self.use_cudagraph
            else None
        )
        self._lock = threading.Lock()
        self._power_monitor = NVMLPowerMonitor(device.index or 0 if device.type == "cuda" else 0)
        self._started_at = time.time()
        self._metrics_lock = threading.Lock()
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._total_energy_joules = 0.0
        self._total_kwh_saved = 0.0
        self._total_co2_kg_saved = 0.0
        self._last_watts: Optional[float] = None
        self._last_j_per_token: Optional[float] = None

    def vram_mb(self) -> float:
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated(self.device) / 1048576.0
        return 0.0

    def warmup(self) -> None:
        """Warm up CUDA kernels & CUDA-graph capture before accepting customer traffic.

        If CUDA-graph capture fails (e.g., MoE dynamic expert routing with torch.where),
        automatically disable CUDA-graph mode and warm up cleanly in eager DP4A mode.
        """
        if self.device.type != "cuda":
            return
        try:
            _ = self.generate_text("Hello", max_tokens=4, temperature=0.0, record_metrics=False)
            print("[dihedral-serve] Startup warmup & CUDA-graph capture complete.", flush=True)
        except Exception as exc:
            if self._cg_decoder is not None:
                print(
                    f"[dihedral-serve] CUDA-graph warmup unsupported for this architecture ({exc}); "
                    "falling back cleanly to eager DP4A mode.",
                    flush=True,
                )
                self._cg_decoder = None
                self.use_cudagraph = False
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                try:
                    _ = self.generate_text("Hello", max_tokens=4, temperature=0.0, record_metrics=False)
                    print("[dihedral-serve] Eager DP4A warmup complete.", flush=True)
                except Exception as exc2:
                    print(f"[dihedral-serve] Eager warmup warning (continuing): {exc2}", flush=True)
            else:
                print(f"[dihedral-serve] Warmup warning (continuing): {exc}", flush=True)

    def _record_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        watts_avg: Optional[float],
        elapsed_s: float,
    ) -> Tuple[Optional[float], float, float]:
        j_per_tok: Optional[float] = None
        if watts_avg is not None and completion_tokens > 0:
            joules = watts_avg * elapsed_s
            j_per_tok = round(joules / completion_tokens, 4)
        else:
            joules = 0.0

        eff_j_per_tok = j_per_tok if j_per_tok is not None else 23.275
        delta_j = max(0.0, FP16_BASELINE_J_PER_TOKEN - eff_j_per_tok)
        kwh_saved = (completion_tokens * delta_j) / 3_600_000.0
        co2_kg_saved = kwh_saved * US_GRID_KG_CO2_PER_KWH

        with self._metrics_lock:
            self._total_requests += 1
            self._total_prompt_tokens += int(prompt_tokens)
            self._total_completion_tokens += int(completion_tokens)
            self._total_energy_joules += joules
            self._total_kwh_saved += kwh_saved
            self._total_co2_kg_saved += co2_kg_saved
            if watts_avg is not None:
                self._last_watts = watts_avg
            if j_per_tok is not None:
                self._last_j_per_token = j_per_tok

        return j_per_tok, kwh_saved, co2_kg_saved

    def health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_id,
            "aliases": self.model_aliases,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "triton_available": bool(triton_available()),
            "cuda_ext_available": bool(cuda_ext_available()),
            "cudagraph_enabled": bool(self.use_cudagraph),
            "nvml_available": bool(self._power_monitor.available),
            "live_watts": self._power_monitor.read_watts(),
            "weight_bits": self.bits,
            "kv_bits": self.kv_bits,
            "vram_allocated_mb": round(self.vram_mb(), 2),
            "non_linear_source": self.non_linear_source,
            "fusion": self.fused_stats,
            "uptime_s": round(time.time() - self._started_at, 1),
        }

    def metrics_payload(self) -> Dict[str, Any]:
        with self._metrics_lock:
            avg_j = (
                round(self._total_energy_joules / self._total_completion_tokens, 4)
                if self._total_energy_joules > 0 and self._total_completion_tokens > 0
                else self._last_j_per_token
            )
            return {
                "model": self.model_id,
                "weight_bits": self.bits,
                "nvml_available": self._power_monitor.available,
                "live_watts": self._power_monitor.read_watts(),
                "last_request_watts": self._last_watts,
                "avg_j_per_token": avg_j,
                "total_requests": self._total_requests,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "estimated_kwh_saved": round(self._total_kwh_saved, 6),
                "estimated_co2_kg_saved": round(self._total_co2_kg_saved, 6),
                "vram_allocated_mb": round(self.vram_mb(), 2),
                "uptime_s": round(time.time() - self._started_at, 1),
            }

    def format_messages(self, messages: List[Dict[str, Any]]) -> str:
        norm_msgs: List[Dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") in (None, "text")
                )
            norm_msgs.append({"role": role, "content": str(content)})

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
        return "\n".join(f"{m['role']}: {m['content']}" for m in norm_msgs) + "\nassistant: "

    @torch.no_grad()
    def generate_text(
        self,
        prompt_text: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        kv_bits_override: Optional[int] = None,
        record_metrics: bool = True,
    ) -> Dict[str, Any]:
        eff_kv_bits = self.kv_bits if kv_bits_override is None else int(kv_bits_override)
        max_new = max(1, int(max_tokens))
        with self._lock:
            enc = self.tokenizer(prompt_text, return_tensors="pt")
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            prompt_tokens = int(input_ids.shape[1])

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new,
                "do_sample": float(temperature) > 1e-4,
                "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                "eos_token_id": self.stop_token_ids or self.tokenizer.eos_token_id,
            }
            if float(temperature) > 1e-4:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            kv_cache: Optional[PackedE8KVCache] = None
            if eff_kv_bits in (2, 3):
                kv_cache = PackedE8KVCache(bits=eff_kv_bits, k_group_size=32, sink_tokens=4, center=True)
                gen_kwargs["past_key_values"] = kv_cache
                gen_kwargs["use_cache"] = True

            sampler = _RequestPowerSampler(self._power_monitor)
            sampler.start()
            try:
                if (
                    self._cg_decoder is not None
                    and eff_kv_bits not in (2, 3)
                    and (prompt_tokens + max_new <= self._cg_decoder.max_cache_len)
                ):
                    t0 = time.perf_counter()
                    out, _ = self._cg_decoder.generate(
                        input_ids=input_ids,
                        max_new_tokens=max_new,
                        eos_token_id=self.stop_token_ids or self.tokenizer.eos_token_id,
                        temperature=float(temperature),
                        top_p=float(top_p),
                    )
                    elapsed_s = max(time.perf_counter() - t0, 1e-6)
                else:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    t0 = time.perf_counter()
                    out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    elapsed_s = max(time.perf_counter() - t0, 1e-6)
            finally:
                watts_avg = sampler.stop()

            gen_ids = out[0, prompt_tokens:]
            completion_tokens = int(gen_ids.shape[0])
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            kv_ratio = round(kv_cache.compression_ratio(), 3) if kv_cache is not None else 1.0
            kv_bytes = kv_cache.memory_bytes() if kv_cache is not None else None
            finish_reason = "length" if completion_tokens >= max_new else "stop"

        j_per_tok = None
        if record_metrics:
            j_per_tok, _, _ = self._record_usage(prompt_tokens, completion_tokens, watts_avg, elapsed_s)

        return {
            "text": text,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "telemetry": {
                "elapsed_s": round(elapsed_s, 4),
                "tok_s": round(completion_tokens / elapsed_s, 2),
                "watts_avg": watts_avg,
                "j_per_token": j_per_tok,
                "vram_allocated_mb": round(self.vram_mb(), 2),
                "weight_bits": self.bits,
                "kv_bits": eff_kv_bits,
                "kv_compression_ratio": kv_ratio,
                "kv_bytes": kv_bytes,
            },
        }

    @torch.no_grad()
    def stream_text(
        self,
        prompt_text: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        kv_bits_override: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Yield incremental text deltas token-by-token, ending with a final summary event."""
        eff_kv_bits = self.kv_bits if kv_bits_override is None else int(kv_bits_override)
        max_new = max(1, int(max_tokens))

        with self._lock:
            enc = self.tokenizer(prompt_text, return_tensors="pt")
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            prompt_tokens = int(input_ids.shape[1])

            sampler = _RequestPowerSampler(self._power_monitor)
            sampler.start()
            t0 = time.perf_counter()
            completion_tokens = 0
            finish_reason = "stop"
            kv_cache: Optional[PackedE8KVCache] = None

            try:
                use_cg = (
                    self._cg_decoder is not None
                    and eff_kv_bits not in (2, 3)
                    and (prompt_tokens + max_new <= self._cg_decoder.max_cache_len)
                )

                if use_cg and self._cg_decoder is not None:
                    gen_ids: List[int] = []
                    emitted_text = ""
                    for tok_id in self._cg_decoder.stream_generate(
                        input_ids=input_ids,
                        max_new_tokens=max_new,
                        eos_token_id=self.stop_token_ids or self.tokenizer.eos_token_id,
                        temperature=float(temperature),
                        top_p=float(top_p),
                    ):
                        gen_ids.append(tok_id)
                        completion_tokens += 1
                        full_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                        # Hold back replacement char if a multi-byte UTF-8 sequence is mid-token
                        if full_text.endswith("\ufffd"):
                            continue
                        delta = full_text[len(emitted_text) :]
                        if delta:
                            emitted_text = full_text
                            yield {"type": "delta", "text": delta}
                    # Flush any remaining buffered text
                    if gen_ids:
                        final_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                        if len(final_text) > len(emitted_text):
                            yield {"type": "delta", "text": final_text[len(emitted_text) :]}
                    finish_reason = "length" if completion_tokens >= max_new else "stop"
                else:
                    from transformers import TextIteratorStreamer

                    streamer = TextIteratorStreamer(
                        self.tokenizer,
                        skip_prompt=True,
                        skip_special_tokens=True,
                    )
                    gen_kwargs: Dict[str, Any] = {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "max_new_tokens": max_new,
                        "do_sample": float(temperature) > 1e-4,
                        "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                        "eos_token_id": self.stop_token_ids or self.tokenizer.eos_token_id,
                        "streamer": streamer,
                    }
                    if float(temperature) > 1e-4:
                        gen_kwargs["temperature"] = float(temperature)
                        gen_kwargs["top_p"] = float(top_p)
                    if eff_kv_bits in (2, 3):
                        kv_cache = PackedE8KVCache(bits=eff_kv_bits, k_group_size=32, sink_tokens=4, center=True)
                        gen_kwargs["past_key_values"] = kv_cache
                        gen_kwargs["use_cache"] = True

                    gen_exc: List[BaseException] = []

                    def _worker() -> None:
                        try:
                            with torch.no_grad():
                                self.model.generate(**gen_kwargs)
                        except BaseException as exc:
                            gen_exc.append(exc)
                            streamer.end()

                    th = threading.Thread(target=_worker, daemon=True)
                    th.start()
                    accum_text_parts: List[str] = []
                    for piece in streamer:
                        if piece:
                            accum_text_parts.append(piece)
                            yield {"type": "delta", "text": piece}
                    th.join()
                    if gen_exc:
                        raise gen_exc[0]
                    full_streamed = "".join(accum_text_parts)
                    if full_streamed:
                        completion_tokens = max(
                            1,
                            len(self.tokenizer.encode(full_streamed, add_special_tokens=False)),
                        )
                    finish_reason = "length" if completion_tokens >= max_new else "stop"

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elapsed_s = max(time.perf_counter() - t0, 1e-6)
            finally:
                watts_avg = sampler.stop()

            j_per_tok, _, _ = self._record_usage(prompt_tokens, completion_tokens, watts_avg, elapsed_s)
            kv_ratio = round(kv_cache.compression_ratio(), 3) if kv_cache is not None else 1.0
            kv_bytes = kv_cache.memory_bytes() if kv_cache is not None else None

        yield {
            "type": "done",
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "telemetry": {
                "elapsed_s": round(elapsed_s, 4),
                "tok_s": round(completion_tokens / elapsed_s, 2),
                "watts_avg": watts_avg,
                "j_per_token": j_per_tok,
                "vram_allocated_mb": round(self.vram_mb(), 2),
                "weight_bits": self.bits,
                "kv_bits": eff_kv_bits,
                "kv_compression_ratio": kv_ratio,
                "kv_bytes": kv_bytes,
            },
        }


def make_handler(engine: DihedralServingEngine, api_key: Optional[str] = None):
    expected_key = (api_key or "").strip()

    class OpenAIRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not expected_key:
                return True
            auth = self.headers.get("Authorization", "").strip()
            if not auth.lower().startswith("bearer "):
                self._send_json(
                    401,
                    {"error": {"message": "Missing Authorization: Bearer token", "type": "auth_error"}},
                )
                return False
            provided = auth[7:].strip()
            if not hmac.compare_digest(provided, expected_key):
                self._send_json(
                    401,
                    {"error": {"message": "Invalid API key", "type": "auth_error"}},
                )
                return False
            return True

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[dihedral-serve] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/"):
                self._send_json(200, engine.health_payload())
                return
            if not self._check_auth():
                return
            if path == "/v1/models":
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": mid,
                                "object": "model",
                                "created": now,
                                "owned_by": "greenaihosting",
                            }
                            for mid in engine.model_aliases
                        ],
                    },
                )
            elif path == "/v1/metrics":
                self._send_json(200, engine.metrics_payload())
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}})

        def _write_sse(self, payload: Any) -> None:
            if isinstance(payload, str):
                chunk = f"data: {payload}\n\n".encode("utf-8")
            else:
                chunk = f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _handle_stream(
            self,
            *,
            is_chat: bool,
            prompt: str,
            req_model: str,
            max_tokens: int,
            temperature: float,
            top_p: float,
            kv_bits_override: Optional[int],
            include_usage: bool,
        ) -> None:
            cmpl_id = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            obj_type = "chat.completion.chunk" if is_chat else "text_completion"

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()

            try:
                if is_chat:
                    self._write_sse(
                        {
                            "id": cmpl_id,
                            "object": obj_type,
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                    )

                final_event: Optional[Dict[str, Any]] = None
                for ev in engine.stream_text(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    kv_bits_override=kv_bits_override,
                ):
                    if ev["type"] == "delta":
                        if is_chat:
                            self._write_sse(
                                {
                                    "id": cmpl_id,
                                    "object": obj_type,
                                    "created": created,
                                    "model": req_model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": ev["text"]},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                        else:
                            self._write_sse(
                                {
                                    "id": cmpl_id,
                                    "object": obj_type,
                                    "created": created,
                                    "model": req_model,
                                    "choices": [
                                        {"index": 0, "text": ev["text"], "finish_reason": None}
                                    ],
                                }
                            )
                    elif ev["type"] == "done":
                        final_event = ev

                finish_reason = final_event["finish_reason"] if final_event else "stop"
                stop_chunk: Dict[str, Any] = {
                    "id": cmpl_id,
                    "object": obj_type,
                    "created": created,
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {} if is_chat else None,
                            "text": "" if not is_chat else None,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                if is_chat:
                    del stop_chunk["choices"][0]["text"]
                else:
                    del stop_chunk["choices"][0]["delta"]
                self._write_sse(stop_chunk)

                if include_usage and final_event:
                    self._write_sse(
                        {
                            "id": cmpl_id,
                            "object": obj_type,
                            "created": created,
                            "model": req_model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": final_event["prompt_tokens"],
                                "completion_tokens": final_event["completion_tokens"],
                                "total_tokens": final_event["total_tokens"],
                            },
                            "dihedral_telemetry": final_event["telemetry"],
                        }
                    )

                self._write_sse("[DONE]")
            except BrokenPipeError:
                pass
            except Exception as exc:
                try:
                    self._write_sse({"error": {"message": str(exc), "type": "server_error"}})
                    self._write_sse("[DONE]")
                except Exception:
                    pass

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                req = json.loads(raw) if raw else {}
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request"}})
                return

            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 512)
            temperature = float(req.get("temperature", 0.2))
            top_p = float(req.get("top_p", 1.0))
            kv_bits_override = req.get("kv_bits")
            stream = bool(req.get("stream", False))
            stream_opts = req.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False
            req_model = str(req.get("model") or engine.model_id)

            if path == "/v1/chat/completions":
                messages = req.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request"}})
                    return
                prompt = engine.format_messages(messages)
                if stream:
                    self._handle_stream(
                        is_chat=True,
                        prompt=prompt,
                        req_model=req_model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        kv_bits_override=kv_bits_override,
                        include_usage=include_usage,
                    )
                    return

                res = engine.generate_text(prompt, max_tokens, temperature, top_p, kv_bits_override)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["text"]},
                                "finish_reason": res["finish_reason"],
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
            elif path == "/v1/completions":
                prompt = req.get("prompt", "")
                if not isinstance(prompt, str):
                    self._send_json(400, {"error": {"message": "`prompt` must be a string", "type": "invalid_request"}})
                    return
                if stream:
                    self._handle_stream(
                        is_chat=False,
                        prompt=prompt,
                        req_model=req_model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        kv_bits_override=kv_bits_override,
                        include_usage=include_usage,
                    )
                    return

                res = engine.generate_text(prompt, max_tokens, temperature, top_p, kv_bits_override)
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": req_model,
                        "choices": [
                            {"index": 0, "text": res["text"], "finish_reason": res["finish_reason"]}
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                        },
                        "dihedral_telemetry": res["telemetry"],
                    },
                )
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}", "type": "not_found"}})

    return OpenAIRequestHandler


def _resolve_packed_dir(args: argparse.Namespace, token: Optional[str]) -> Optional[str]:
    if args.packed_dir:
        return args.packed_dir
    packed_repo = (args.packed_repo or os.environ.get("DIHEDRAL_PACKED_REPO") or "").strip()
    if not packed_repo:
        return None

    from huggingface_hub import HfApi, snapshot_download

    explicit_sub = (args.packed_subdir or os.environ.get("DIHEDRAL_PACKED_SUBDIR") or "").strip()
    candidates = [explicit_sub] if explicit_sub else [f"e8p_{args.bits}b_gptq", f"e8p_{args.bits}b"]

    cache_root = Path(args.cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    local_root = cache_root / "packed_repos" / packed_repo.replace("/", "__")

    # Fast local cache hit
    for cand in candidates:
        local_cand = local_root / cand
        if (local_cand / "e8p_manifest.json").is_file():
            return str(local_cand)

    # Probe HF repo files to pick e8p_{bits}b_gptq if present, else e8p_{bits}b
    chosen = candidates[0]
    if len(candidates) > 1:
        try:
            repo_files = set(HfApi(token=token).list_repo_files(packed_repo))
            for cand in candidates:
                if f"{cand}/e8p_manifest.json" in repo_files:
                    chosen = cand
                    break
        except Exception:
            pass

    print(
        f"[dihedral-serve] Syncing pre-packed bundle {packed_repo}/{chosen} -> {local_root}...",
        flush=True,
    )
    snapshot_download(
        repo_id=packed_repo,
        allow_patterns=[f"{chosen}/*"],
        local_dir=str(local_root),
        token=token,
    )
    candidate = local_root / chosen
    if not (candidate / "e8p_manifest.json").is_file():
        raise FileNotFoundError(
            f"Expected {candidate / 'e8p_manifest.json'} after downloading {packed_repo}/{chosen}"
        )
    return str(candidate)


def load_engine(args: argparse.Namespace) -> DihedralServingEngine:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    token = os.environ.get("HF_TOKEN") or None

    if device.type == "cuda":
        cc_major = torch.cuda.get_device_capability(device)[0]
        cfg = AutoConfig.from_pretrained(args.model, token=token)
        cfg_dt = getattr(cfg, "torch_dtype", None) or getattr(cfg, "dtype", None)
        dtype = torch.bfloat16 if (cc_major >= 8 and cfg_dt in (torch.bfloat16, "bfloat16")) else torch.float16
    else:
        dtype = torch.float32

    print(f"[dihedral-serve] Loading tokenizer for {args.model} (device={device}, dtype={dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    packed_dir = _resolve_packed_dir(args, token)
    fused_stats: Dict[str, float] = {}
    non_linear_source = "full_base"

    if packed_dir:
        print(
            f"[dihedral-serve] Fast-loading pre-packed E8P weights from {packed_dir} (zero 140 GB FP16 download)...",
            flush=True,
        )
        model, info = load_packed_causal_lm(
            base_model=args.model,
            packed_dir=packed_dir,
            device=device,
            dtype=dtype,
            fuse=args.fuse,
            token=token,
            cache_dir=args.cache_dir,
        )
        fused_stats = info.get("fusion", {})
        eff_bits = int(info.get("bits", args.bits))
        non_linear_source = str(info.get("non_linear_source", "packed"))
    elif args.bits in (2, 3, 4):
        print(f"[dihedral-serve] Packing weights on the fly to {args.bits}-bit E8P (fuse={args.fuse})...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, low_cpu_mem_usage=True, token=token
        ).eval()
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
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, low_cpu_mem_usage=True, token=token
        ).eval()
        model.to(device)
        eff_bits = 16

    aliases = [a.strip() for a in (args.model_alias or "").split(",") if a.strip()]
    if "70b" in args.model.lower() and "llama-3.3-70b-dihedral-e8" not in aliases:
        aliases.append("llama-3.3-70b-dihedral-e8")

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
        model_aliases=aliases,
        non_linear_source=non_linear_source,
    )
    if args.warmup and device.type == "cuda":
        engine.warmup()
    print(f"[dihedral-serve] Ready: {json.dumps(engine.health_payload())}", flush=True)
    return engine


def main() -> None:
    default_bits = int(os.environ.get("GREENAI_BITS") or "4")
    parser = argparse.ArgumentParser(
        description="Production OpenAI-compatible serving server for bit-packed Dihedral-E8 LLMs."
    )
    parser.add_argument("--model", type=str, required=True, help="HuggingFace base model ID or local path")
    parser.add_argument("--packed-dir", type=str, default="", help="Local pre-packed E8P directory")
    parser.add_argument(
        "--packed-repo",
        type=str,
        default=os.environ.get("DIHEDRAL_PACKED_REPO", ""),
        help="Optional HF repo containing e8p_{bits}b_gptq/ (defaults to $DIHEDRAL_PACKED_REPO)",
    )
    parser.add_argument("--packed-subdir", type=str, default="", help="Override subdir inside --packed-repo")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=os.environ.get("HF_HOME", "/workspace/hf_cache"),
        help="Persistent cache dir for packed shards & non-linear weights",
    )
    parser.add_argument("--bits", type=int, choices=[2, 3, 4, 16], default=default_bits)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--refine-scale", action="store_true")
    parser.add_argument("--fuse", action="store_true", default=True, help="Fuse QKV & Gate+Up E8P projections (default on)")
    parser.add_argument("--no-fuse", dest="fuse", action="store_false")
    parser.add_argument("--kv-bits", type=int, choices=[2, 3, 16], default=16, help="Optional PackedE8KVCache bit-width")
    parser.add_argument("--cudagraph", action="store_true", help="Enable CUDA-graph static-cache decode")
    parser.add_argument("--max-cache-len", type=int, default=4096, help="StaticCache max sequence length for --cudagraph")
    parser.add_argument("--warmup", action="store_true", default=True, help="Run startup warmup on CUDA (default on)")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("VLLM_API_KEY") or os.environ.get("DIHEDRAL_API_KEY") or "",
        help="Bearer API key for /v1/* routes (defaults to $VLLM_API_KEY)",
    )
    parser.add_argument("--model-alias", type=str, default="", help="Comma-separated extra model IDs to advertise")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    engine = load_engine(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, api_key=args.api_key))

    def _shutdown_handler(signum: int, _frame: Any) -> None:
        print(f"\n[dihedral-serve] Received signal {signum}; shutting down cleanly...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    auth_status = "enabled (Bearer)" if args.api_key else "disabled"
    print(
        f"[dihedral-serve] Listening on http://{args.host}:{args.port} "
        f"(SSE streaming=on, auth={auth_status})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
