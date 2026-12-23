"""Decoder primitives: RMSNorm, RoPE, causal attention, SwiGLU."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DihedralConfig
from .geometry_modules import GeometricAttentionBias


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * x * rms


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = max_seq_len
        self._build(max_seq_len)

    def _build(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)
        self.max_seq_len = seq_len

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        freq_scale: Union[float, torch.Tensor] = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq = q.size(-2)
        if seq > self.max_seq_len:
            self._build(seq)
        if isinstance(freq_scale, torch.Tensor) or float(freq_scale) != 1.0:
            t = torch.arange(seq, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
            scale = freq_scale.to(device=t.device, dtype=t.dtype) if isinstance(freq_scale, torch.Tensor) else float(freq_scale)
            freqs = torch.outer(t, self.inv_freq * scale)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()[None, None, :, :].to(dtype=q.dtype)
            sin = emb.sin()[None, None, :, :].to(dtype=q.dtype)
        else:
            cos = self.cos[:, :, :seq, :].to(dtype=q.dtype)
            sin = self.sin[:, :, :seq, :].to(dtype=q.dtype)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)
        return q, k


class CausalSelfAttention(nn.Module):
    def __init__(self, config: DihedralConfig, geom_bias: Optional[GeometricAttentionBias] = None) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, config.max_seq_len, config.rope_theta)
        self.geom_bias = geom_bias

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope_scale: Union[float, torch.Tensor] = 1.0,
    ) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = self.rope(q, k, freq_scale=rope_scale)

        if self.geom_bias is None:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores + self.geom_bias(x).to(dtype=scores.dtype)
            causal = torch.ones(seq, seq, device=x.device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
            if attn_mask is not None:
                scores = scores + attn_mask
            weights = F.softmax(scores, dim=-1)
            if self.dropout and self.training:
                weights = F.dropout(weights, p=self.dropout)
            y = torch.matmul(weights, v)

        y = y.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, config: DihedralConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
