"""CUDA-Graph Static-Cache Decode Engine for Dihedral-E8 (`PackedE8Linear`) models.

Captures the entire multi-layer 1-token autoregressive decode step (all fused QKV/MLP
E8P linear kernels, RMSNorms, RoPE, SDPA on StaticCache, and lm_head) into a single
`torch.cuda.CUDAGraph`, eliminating Python dispatch & per-layer launch overhead.

Works with any HuggingFace Llama / Qwen2 / Mistral CausalLM packed with `PackedE8Linear`
(unfused or fused via `fuse_packed_transformer_projections`).
"""

from __future__ import annotations

import time
from typing import Dict, Iterator, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn


class CUDAGraphE8Decoder:
    """Reusable CUDA-graph accelerated decoder backed by HuggingFace StaticCache."""

    def __init__(
        self,
        model: nn.Module,
        max_batch_size: int = 1,
        max_cache_len: int = 2048,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.max_batch_size = int(max_batch_size)
        self.max_cache_len = int(max_cache_len)
        self.device = device if device is not None else next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_bsz: int = -1
        self._static_cache = None
        self._static_input_ids: Optional[torch.Tensor] = None
        self._static_cache_pos: Optional[torch.Tensor] = None
        self._static_logits: Optional[torch.Tensor] = None

    def _make_static_cache(self, batch_size: int):
        from transformers.cache_utils import StaticCache

        cfg = self.model.config
        try:
            return StaticCache(
                config=cfg,
                max_batch_size=batch_size,
                max_cache_len=self.max_cache_len,
                device=self.device,
                dtype=self.dtype,
            )
        except TypeError:
            # transformers >= 4.50 simplified StaticCache signature
            return StaticCache(
                config=cfg,
                batch_size=batch_size,
                max_cache_len=self.max_cache_len,
                device=self.device,
                dtype=self.dtype,
            )

    def _reset_cache(self) -> None:
        if self._static_cache is None:
            return
        if hasattr(self._static_cache, "reset"):
            self._static_cache.reset()
            return
        for k_cache in getattr(self._static_cache, "key_cache", ()):
            k_cache.zero_()
        for v_cache in getattr(self._static_cache, "value_cache", ()):
            v_cache.zero_()

    @torch.no_grad()
    def _ensure_captured(self, batch_size: int) -> None:
        if self._graph is not None and self._captured_bsz == batch_size:
            return
        if self.device.type != "cuda":
            raise RuntimeError("CUDAGraphE8Decoder requires a CUDA device")

        self._static_cache = self._make_static_cache(batch_size)
        self._static_input_ids = torch.zeros((batch_size, 1), dtype=torch.long, device=self.device)
        self._static_cache_pos = torch.zeros((1,), dtype=torch.long, device=self.device)

        # Warmup eager runs on a side stream so JIT kernels & lazy LUT caches initialize cleanly
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for step in range(3):
                self._static_cache_pos.fill_(step)
                pos_ids = self._static_cache_pos.unsqueeze(0).expand(batch_size, 1)
                _ = self.model(
                    input_ids=self._static_input_ids,
                    position_ids=pos_ids,
                    past_key_values=self._static_cache,
                    cache_position=self._static_cache_pos,
                    use_cache=True,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        # Capture the 1-token decode step cleanly
        self._reset_cache()
        self._static_cache_pos.fill_(1)
        pos_ids = self._static_cache_pos.unsqueeze(0).expand(batch_size, 1)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = self.model(
                input_ids=self._static_input_ids,
                position_ids=pos_ids,
                past_key_values=self._static_cache,
                cache_position=self._static_cache_pos,
                use_cache=True,
            )
            self._static_logits = out.logits
        torch.cuda.synchronize(self.device)
        self._graph = g
        self._captured_bsz = batch_size

    @staticmethod
    def _sample_next(logits_2d: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        if temperature <= 1e-4:
            return torch.argmax(logits_2d, dim=-1, keepdim=True)
        probs = torch.softmax(logits_2d.float() / temperature, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs.div_(sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12))
            next_sorted = torch.multinomial(sorted_probs, num_samples=1)
            return sorted_idx.gather(-1, next_sorted)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _normalize_stop_ids(
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> Set[int]:
        ids: Set[int] = set()
        if isinstance(eos_token_id, int):
            ids.add(int(eos_token_id))
        elif eos_token_id is not None:
            ids.update(int(x) for x in eos_token_id)
        if stop_token_ids is not None:
            ids.update(int(x) for x in stop_token_ids)
        return ids

    @torch.no_grad()
    def stream_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        min_new_tokens: int = 0,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Iterator[int]:
        """Yield generated token IDs one by one using the captured CUDA graph (batch_size == 1)."""
        input_ids = input_ids.to(self.device)
        bsz, prompt_len = input_ids.shape
        if bsz != 1:
            raise ValueError(f"stream_generate requires batch_size == 1, got {bsz}")
        if prompt_len + max_new_tokens > self.max_cache_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_cache_len ({self.max_cache_len})"
            )

        stop_ids = self._normalize_stop_ids(eos_token_id, stop_token_ids)
        self._ensure_captured(1)
        assert self._graph is not None
        assert self._static_input_ids is not None
        assert self._static_cache_pos is not None
        assert self._static_logits is not None

        self._reset_cache()
        prefill_pos = torch.arange(prompt_len, device=self.device, dtype=torch.long)
        prefill_out = self.model(
            input_ids=input_ids,
            past_key_values=self._static_cache,
            cache_position=prefill_pos,
            use_cache=True,
        )
        next_tok = self._sample_next(prefill_out.logits[:, -1, :], temperature, top_p)
        tok_id = int(next_tok.item())
        if tok_id in stop_ids and min_new_tokens <= 0:
            return
        yield tok_id

        for step in range(1, max_new_tokens):
            if tok_id in stop_ids and step >= min_new_tokens:
                break
            self._static_input_ids.copy_(next_tok)
            self._static_cache_pos.fill_(prompt_len + step - 1)
            self._graph.replay()
            next_tok = self._sample_next(self._static_logits[:, -1, :], temperature, top_p)
            tok_id = int(next_tok.item())
            if tok_id in stop_ids and step >= min_new_tokens:
                break
            yield tok_id

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        min_new_tokens: int = 0,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Prefill eagerly into StaticCache, then replay the captured CUDA graph per decode token."""
        input_ids = input_ids.to(self.device)
        bsz, prompt_len = input_ids.shape
        if prompt_len + max_new_tokens > self.max_cache_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_cache_len ({self.max_cache_len})"
            )

        self._ensure_captured(bsz)
        assert self._graph is not None
        assert self._static_input_ids is not None
        assert self._static_cache_pos is not None
        assert self._static_logits is not None

        self._reset_cache()
        torch.cuda.synchronize(self.device)
        t_prefill0 = time.perf_counter()

        # Eager prefill into the StaticCache
        prefill_pos = torch.arange(prompt_len, device=self.device, dtype=torch.long)
        prefill_out = self.model(
            input_ids=input_ids,
            past_key_values=self._static_cache,
            cache_position=prefill_pos,
            use_cache=True,
        )
        next_tok = self._sample_next(prefill_out.logits[:, -1, :], temperature, top_p)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_prefill0

        generated = [next_tok.clone()]
        t_dec0 = time.perf_counter()
        finished = torch.zeros((bsz, 1), dtype=torch.bool, device=self.device)
        stop_ids = self._normalize_stop_ids(eos_token_id)

        for step in range(1, max_new_tokens):
            if stop_ids and step >= min_new_tokens:
                for sid in stop_ids:
                    finished |= next_tok == sid
                if bool(finished.all().item()):
                    break
            self._static_input_ids.copy_(next_tok)
            self._static_cache_pos.fill_(prompt_len + step - 1)
            self._graph.replay()
            next_tok = self._sample_next(self._static_logits[:, -1, :], temperature, top_p)
            generated.append(next_tok.clone())

        torch.cuda.synchronize(self.device)
        decode_s = max(time.perf_counter() - t_dec0, 1e-6)
        gen_cat = torch.cat(generated, dim=1)
        out_ids = torch.cat([input_ids, gen_cat], dim=1)
        n_gen = int(gen_cat.shape[1])
        decode_toks = max(n_gen - 1, 1) * bsz
        metrics = {
            "prompt_tokens": float(prompt_len),
            "new_tokens": float(n_gen * bsz),
            "prefill_s": round(prefill_s, 4),
            "decode_s": round(decode_s, 4),
            "decode_tok_s": round(decode_toks / decode_s, 2),
            "total_tok_s": round((n_gen * bsz) / max(prefill_s + decode_s, 1e-6), 2),
        }
        return out_ids, metrics
