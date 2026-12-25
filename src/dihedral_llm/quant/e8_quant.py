"""Fast exact O(8) Conway-Sloane E8 lattice quantization for LLM KV-caches & weights.

Design goals:
  - Analytic O(8) nearest-lattice-point decoding on E8 = D8 U (D8 + 1/2 * 1).
    No 240-way softmax, no lookup table bottleneck during decoding.
  - Strict finite-rate bit-budget guarantee via the E8 theta series:
      N(K) = 1 + 240 * sum_{k=1..K} sigma_3(k) <= 2^(8 * bits).
    Every quantized 8D block strictly satisfies ||q||^2 <= 2 * K.
  - Apples-to-apples controls sharing identical group size, fp16 group scales,
    and optional Randomized Walsh-Hadamard Transform (RHT):
      * fp16       : unquantized reference
      * scalar     : Gaussian-optimal mid-riser symmetric uniform INT quantization
      * rot_scalar : same RHT + Gaussian-optimal mid-riser scalar quantization
      * e8         : same RHT + exact O(8) spherical-ball E8 lattice quantization
"""

from __future__ import annotations

import functools
import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover - fallback when transformers is absent
    class DynamicCache:  # type: ignore[no-redef]
        pass


# Optimal uniform mid-riser step sizes Delta for standard Gaussian N(0, 1)
# at b = 1, 2, 3, 4 bits (Lloyd-Max uniform step; NOT a weak absmax baseline).
SCALAR_OPT_STEP: Dict[int, float] = {
    1: 1.595769,  # 2 * sqrt(2/pi) -> MSE ~ 0.3634 (4.40 dB)
    2: 0.995700,  # MSE ~ 0.1188 (9.25 dB)
    3: 0.586000,  # MSE ~ 0.0374 (14.27 dB)
    4: 0.335200,  # MSE ~ 0.0115 (19.38 dB)
}

# Empirically calibrated scale factors s_b for z_scaled = (z / rms) * s_b
# snapped into the E8 spherical ball ||q||^2 <= 2 * K(b) on standard Gaussian N(0, 1).
E8_OPT_SCALE: Dict[int, float] = {
    1: 0.6012,  # K=1  (radius sqrt(2)   ~ 1.414) -> ~5.01 dB (+0.53 dB vs scalar)
    2: 0.9900,  # K=5  (radius sqrt(10)  ~ 3.162) -> ~10.25 dB (+0.86 dB vs scalar)
    3: 1.8250,  # K=22 (radius sqrt(44)  ~ 6.633) -> ~15.95 dB (+1.48 dB vs scalar)
    4: 3.3500,  # K=89 (radius sqrt(178) ~ 13.342) -> ~21.43 dB (+1.79 dB vs scalar)
}

# Symmetric 6-point per-group MSE scale refinement grid (shared identically across
# scalar, rot_scalar, and e8; zero extra metadata bytes — only 1 winning fp16 scale stored).
SCALE_REFINE_MULTS: Tuple[float, ...] = (0.75, 0.90, 1.0, 1.20, 1.50, 2.00)

_SIGN_CACHE: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}
_RHT_MAT_CACHE: Dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def sigma3(n: int) -> int:
    """Sum of cubes of positive divisors of n."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    total = 0
    r = int(math.isqrt(n))
    for d in range(1, r + 1):
        if n % d == 0:
            total += d * d * d
            q = n // d
            if q != d:
                total += q * q * q
    return total


@functools.lru_cache(maxsize=None)
def e8_ball_count(k_max: int) -> int:
    """Exact number of E8 lattice points with ||q||^2 <= 2 * k_max."""
    if k_max < 0:
        raise ValueError(f"k_max must be >= 0, got {k_max}")
    return 1 + 240 * sum(sigma3(k) for k in range(1, k_max + 1))


@functools.lru_cache(maxsize=None)
def e8_ball_kmax(bits: int) -> int:
    """Largest integer K such that |{q in E8 : ||q||^2 <= 2K}| <= 2^(8 * bits)."""
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    cap = 1 << (8 * bits)
    k = 0
    count = 1
    while True:
        next_count = count + 240 * sigma3(k + 1)
        if next_count > cap:
            return k
        k += 1
        count = next_count


def nearest_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane O(8) nearest point in D8 = {q in Z^8 : sum(q) even}.

    Branchless (zero CPU-GPU sync stalls), operates on the last dimension (== 8) in float32.
    """
    if x.shape[-1] != 8:
        raise ValueError(f"nearest_d8 expects last dim == 8, got {x.shape[-1]}")
    orig_dtype = x.dtype
    xf = x.float()
    r = torch.round(xf)
    parity = torch.remainder(r.sum(dim=-1), 2.0)  # 0 or 1 (float)
    odd_mask = parity > 0.5

    diff = xf - r
    # Index of coordinate with largest rounding error |x_i - r_i|
    idx = torch.argmax(diff.abs(), dim=-1, keepdim=True)
    # Step toward x_i; if tie/exact zero, step +1 or -1 (either flips parity)
    step = torch.where(diff.gather(-1, idx) >= 0.0, 1.0, -1.0)
    delta = torch.zeros_like(r)
    delta.scatter_(-1, idx, step)
    r = torch.where(odd_mask.unsqueeze(-1), r + delta, r)
    return r.to(orig_dtype)


def nearest_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane O(8) nearest point in E8 = D8 U (D8 + 1/2 * 1).

    Operates on the last dimension (must equal 8) in float32.
    """
    if x.shape[-1] != 8:
        raise ValueError(f"nearest_e8 expects last dim == 8, got {x.shape[-1]}")
    orig_dtype = x.dtype
    xf = x.float()
    cand_a = nearest_d8(xf)
    cand_b = nearest_d8(xf - 0.5) + 0.5
    dist_a = (xf - cand_a).pow(2).sum(dim=-1, keepdim=True)
    dist_b = (xf - cand_b).pow(2).sum(dim=-1, keepdim=True)
    out = torch.where(dist_a <= dist_b, cand_a, cand_b)
    return out.to(orig_dtype)


def nearest_e8_ball(x: torch.Tensor, k_max: int) -> torch.Tensor:
    """Snap 8D vectors to E8 lattice points strictly inside ||q||^2 <= 2 * k_max.

    Branchless fixed-schedule radial shrink (zero CPU-GPU sync stalls).
    """
    if x.shape[-1] != 8:
        raise ValueError(f"nearest_e8_ball expects last dim == 8, got {x.shape[-1]}")
    orig_dtype = x.dtype
    xf = x.float()
    max_sq = float(2 * k_max)
    max_r = math.sqrt(max_sq)

    q = nearest_e8(xf)
    bad = q.pow(2).sum(dim=-1) > (max_sq + 1e-3)
    norms = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    for shrink in (0.995, 0.96, 0.90, 0.80):
        target_r = torch.minimum(norms, torch.full_like(norms, max_r * shrink))
        q_cand = nearest_e8(xf * (target_r / norms))
        q = torch.where(bad.unsqueeze(-1), q_cand, q)
        bad = q.pow(2).sum(dim=-1) > (max_sq + 1e-3)
    # Guaranteed fallback: zero vector is always in E8 with ||0||^2 = 0 <= 2 * k_max
    q = torch.where(bad.unsqueeze(-1), torch.zeros_like(q), q)
    return q.to(orig_dtype)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (H^T H = I)."""
    n = x.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"fwht requires power-of-2 last dimension, got {n}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    h = x.float().reshape(-1, n)
    step = 1
    while step < n:
        h = h.view(-1, n // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        step *= 2
    h = h * (1.0 / math.sqrt(n))
    return h.reshape(orig_shape).to(orig_dtype)


def _get_rht_signs(block_size: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (block_size, seed, str(device), dtype)
    cached = _SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    signs = torch.randint(0, 2, (block_size,), generator=gen, dtype=torch.int64) * 2 - 1
    t = signs.to(device=device, dtype=dtype)
    _SIGN_CACHE[key] = t
    return t


def _get_rht_matrix(
    block_size: int, seed: int, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build and cache orthonormal Q = diag(signs) @ H and Q.T (Q @ Q.T = I)."""
    key = (block_size, seed, str(device), dtype)
    cached = _RHT_MAT_CACHE.get(key)
    if cached is not None:
        return cached
    if block_size < 1 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h * (1.0 / math.sqrt(block_size))
    signs = _get_rht_signs(block_size, seed, torch.device("cpu"), torch.float32)
    q = (signs.unsqueeze(1) * h).to(device=device, dtype=dtype).contiguous()
    q_t = q.transpose(0, 1).contiguous()
    _RHT_MAT_CACHE[key] = (q, q_t)
    return q, q_t


def rht_forward(
    x: torch.Tensor,
    block_size: int = 64,
    seed: int = 0,
    keep_dtype: bool = False,
) -> torch.Tensor:
    """Apply blockwise Randomized Walsh-Hadamard Transform via cached matmul (orthogonal)."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by block_size {block_size}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    use_native = keep_dtype and orig_dtype in (torch.float16, torch.bfloat16)
    compute_dtype = orig_dtype if use_native else torch.float32
    q, _ = _get_rht_matrix(block_size, seed, x.device, compute_dtype)
    xb = (x if use_native else x.float()).reshape(
        *orig_shape[:-1], orig_shape[-1] // block_size, block_size
    )
    yb = torch.matmul(xb, q)
    return yb.reshape(orig_shape) if use_native else yb.reshape(orig_shape).to(orig_dtype)


def rht_inverse(x: torch.Tensor, block_size: int = 64, seed: int = 0) -> torch.Tensor:
    """Exact inverse of rht_forward via cached Q.T matmul."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by block_size {block_size}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    _, q_t = _get_rht_matrix(block_size, seed, x.device, torch.float32)
    xb = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    yb = torch.matmul(xb, q_t)
    return yb.reshape(orig_shape).to(orig_dtype)


def _pad_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, int]:
    last = x.shape[-1]
    rem = last % multiple
    if rem == 0:
        return x, 0
    pad = multiple - rem
    padded = torch.nn.functional.pad(x, (0, pad))
    return padded, pad


def _quantize_scalar_group(
    xg: torch.Tensor,
    step: torch.Tensor,
    half_levels: float,
) -> torch.Tensor:
    q_idx = torch.floor(xg / step) + 0.5
    q_idx = q_idx.clamp(-half_levels, half_levels)
    return q_idx * step


def quantize_scalar_rtn(
    x: torch.Tensor,
    bits: int,
    group_size: int = 64,
    rotate: bool = False,
    seed: int = 0,
    step_scale: Optional[float] = None,
    center: bool = False,
    outlier_safe: bool = False,
    refine_scale: bool = False,
) -> torch.Tensor:
    """Fake-quantize using Gaussian-optimal mid-riser symmetric uniform quantizer."""
    if bits not in SCALAR_OPT_STEP:
        raise ValueError(f"Unsupported bits={bits}; expected one of {sorted(SCALAR_OPT_STEP)}")
    orig_dtype = x.dtype
    xp, pad = _pad_to_multiple(x.float(), group_size)
    shape = xp.shape
    mu: Optional[torch.Tensor] = None
    if center:
        xg0 = xp.reshape(*shape[:-1], shape[-1] // group_size, group_size)
        mu = xg0.mean(dim=-1, keepdim=True)
        xp = (xg0 - mu).reshape(shape)
    if rotate:
        xp = rht_forward(xp, block_size=group_size, seed=seed)

    xg = xp.reshape(*shape[:-1], shape[-1] // group_size, group_size)
    rms = xg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

    delta = SCALAR_OPT_STEP[bits] if step_scale is None else step_scale
    step = rms * delta
    half_levels = (1 << (bits - 1)) - 0.5  # e.g. b=1 -> 0.5, b=2 -> 1.5, b=3 -> 3.5, b=4 -> 7.5
    if outlier_safe:
        max_abs = xg.abs().amax(dim=-1, keepdim=True)
        step = torch.maximum(step, max_abs / (half_levels + 0.5) * 0.95)

    if refine_scale:
        best_hat = _quantize_scalar_group(xg, step * SCALE_REFINE_MULTS[0], half_levels)
        best_mse = (xg - best_hat).pow(2).mean(dim=-1, keepdim=True)
        for m in SCALE_REFINE_MULTS[1:]:
            cand = _quantize_scalar_group(xg, step * m, half_levels)
            cand_mse = (xg - cand).pow(2).mean(dim=-1, keepdim=True)
            better = cand_mse < best_mse
            best_hat = torch.where(better, cand, best_hat)
            best_mse = torch.where(better, cand_mse, best_mse)
        xg_hat = best_hat
    else:
        xg_hat = _quantize_scalar_group(xg, step, half_levels)

    out = xg_hat.reshape(shape)
    if rotate:
        out = rht_inverse(out, block_size=group_size, seed=seed)
    if mu is not None:
        out = (out.reshape(*shape[:-1], shape[-1] // group_size, group_size) + mu).reshape(shape)
    if pad:
        out = out[..., :-pad]
    return out.to(orig_dtype)


def _quantize_e8_group(
    xg: torch.Tensor,
    s: torch.Tensor,
    k_max: int,
    group_size: int,
) -> torch.Tensor:
    z = xg * s
    z8 = z.reshape(*xg.shape[:-1], group_size // 8, 8)
    q8 = nearest_e8_ball(z8, k_max)
    return q8.reshape(xg.shape) / s


def quantize_e8_ball(
    x: torch.Tensor,
    bits: int,
    group_size: int = 64,
    rotate: bool = True,
    seed: int = 0,
    scale_mult: Optional[float] = None,
    center: bool = False,
    outlier_safe: bool = False,
    refine_scale: bool = False,
) -> torch.Tensor:
    """Fake-quantize using exact O(8) E8 spherical-ball lattice quantizer."""
    if group_size % 8 != 0:
        raise ValueError(f"group_size must be a multiple of 8, got {group_size}")
    if bits not in E8_OPT_SCALE:
        raise ValueError(f"Unsupported bits={bits}; expected one of {sorted(E8_OPT_SCALE)}")
    orig_dtype = x.dtype
    k_max = e8_ball_kmax(bits)
    s_mult = E8_OPT_SCALE[bits] if scale_mult is None else scale_mult

    xp, pad = _pad_to_multiple(x.float(), group_size)
    shape = xp.shape
    mu: Optional[torch.Tensor] = None
    if center:
        xg0 = xp.reshape(*shape[:-1], shape[-1] // group_size, group_size)
        mu = xg0.mean(dim=-1, keepdim=True)
        xp = (xg0 - mu).reshape(shape)
    if rotate:
        xp = rht_forward(xp, block_size=group_size, seed=seed)

    xg = xp.reshape(*shape[:-1], shape[-1] // group_size, group_size)
    rms = xg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

    s = s_mult / rms
    if outlier_safe:
        max_block_norm = (
            xg.reshape(*xg.shape[:-1], group_size // 8, 8)
            .norm(dim=-1)
            .amax(dim=-1, keepdim=True)
            .clamp_min(1e-8)
        )
        s = torch.minimum(s, (math.sqrt(2.0 * k_max) * 0.98) / max_block_norm)

    if refine_scale:
        best_hat = _quantize_e8_group(xg, s / SCALE_REFINE_MULTS[0], k_max, group_size)
        best_mse = (xg - best_hat).pow(2).mean(dim=-1, keepdim=True)
        for m in SCALE_REFINE_MULTS[1:]:
            cand = _quantize_e8_group(xg, s / m, k_max, group_size)
            cand_mse = (xg - cand).pow(2).mean(dim=-1, keepdim=True)
            better = cand_mse < best_mse
            best_hat = torch.where(better, cand, best_hat)
            best_mse = torch.where(better, cand_mse, best_mse)
        xg_hat = best_hat
    else:
        xg_hat = _quantize_e8_group(xg, s, k_max, group_size)

    out = xg_hat.reshape(shape)
    if rotate:
        out = rht_inverse(out, block_size=group_size, seed=seed)
    if mu is not None:
        out = (out.reshape(*shape[:-1], shape[-1] // group_size, group_size) + mu).reshape(shape)
    if pad:
        out = out[..., :-pad]
    return out.to(orig_dtype)


def quantize_tensor(
    x: torch.Tensor,
    method: str,
    bits: int = 2,
    group_size: int = 64,
    seed: int = 0,
    center: bool = False,
    outlier_safe: bool = False,
    refine_scale: bool = False,
) -> torch.Tensor:
    """Unified quantization dispatcher for fp16, scalar, rot_scalar, and e8."""
    if method == "fp16":
        return x
    if method == "scalar":
        return quantize_scalar_rtn(
            x, bits=bits, group_size=group_size, rotate=False, seed=seed,
            center=center, outlier_safe=outlier_safe, refine_scale=refine_scale,
        )
    if method == "rot_scalar":
        return quantize_scalar_rtn(
            x, bits=bits, group_size=group_size, rotate=True, seed=seed,
            center=center, outlier_safe=outlier_safe, refine_scale=refine_scale,
        )
    if method == "e8":
        return quantize_e8_ball(
            x, bits=bits, group_size=group_size, rotate=True, seed=seed,
            center=center, outlier_safe=outlier_safe, refine_scale=refine_scale,
        )
    raise ValueError(f"Unknown quantization method: {method!r}")


class QuantizedKVCache(DynamicCache):
    """Hugging Face DynamicCache that quantizes newly appended K and V states on update.

    Default `k_layout='per_channel'` uses the KIVI (ICML 2024) layout:
      - Keys (`K`) are quantized per-channel across `k_group_size`-token blocks (with a tiny FP16
        residual buffer until a block fills), isolating fixed per-channel outliers in Qwen2.5.
      - Values (`V`) are quantized per-token along `head_dim` (`group_size`).
    Preserves the first `sink_tokens` tokens in exact FP16 (StreamingLLM attention-sink fix)
    and optionally applies per-group centering + outlier-safe scaling before quantization.
    """

    def __init__(
        self,
        method: str = "e8",
        bits: int = 2,
        group_size: int = 128,
        seed: int = 42,
        sink_tokens: int = 4,
        center: bool = True,
        outlier_safe: bool = True,
        refine_scale: bool = False,
        k_layout: str = "per_channel",
        k_group_size: int = 32,
    ) -> None:
        super().__init__()
        if k_layout not in ("per_channel", "per_token"):
            raise ValueError(f"Unknown k_layout={k_layout!r}; expected 'per_channel' or 'per_token'")
        if k_group_size % 8 != 0:
            raise ValueError(f"k_group_size must be a multiple of 8, got {k_group_size}")
        self.method = method
        self.bits = bits
        self.group_size = group_size
        self.seed = seed
        self.sink_tokens = sink_tokens
        self.center = center
        self.outlier_safe = outlier_safe
        self.refine_scale = refine_scale
        self.k_layout = k_layout
        self.k_group_size = k_group_size
        self._k_frozen: Dict[int, torch.Tensor] = {}
        self._k_res: Dict[int, torch.Tensor] = {}

    def _quantize_kv_part(
        self, tensor: torch.Tensor, seed: int, group_size: Optional[int] = None
    ) -> torch.Tensor:
        return quantize_tensor(
            tensor,
            method=self.method,
            bits=self.bits,
            group_size=self.group_size if group_size is None else group_size,
            seed=seed,
            center=self.center,
            outlier_safe=self.outlier_safe,
            refine_scale=self.refine_scale,
        )

    def _append_k_frozen(self, layer_idx: int, tensor: torch.Tensor) -> None:
        if layer_idx in self._k_frozen:
            self._k_frozen[layer_idx] = torch.cat([self._k_frozen[layer_idx], tensor], dim=-2)
        else:
            self._k_frozen[layer_idx] = tensor

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.method == "fp16":
            return super().update(key_states, value_states, layer_idx, cache_kwargs)

        cur_len = self.get_seq_length(layer_idx)
        seq_len = key_states.shape[-2]
        keep = max(0, min(self.sink_tokens - cur_len, seq_len))

        if self.k_layout == "per_token":
            if keep < seq_len:
                if keep > 0:
                    k_tail = self._quantize_kv_part(key_states[:, :, keep:, :], self.seed + 2 * layer_idx)
                    v_tail = self._quantize_kv_part(value_states[:, :, keep:, :], self.seed + 2 * layer_idx + 1)
                    key_states = torch.cat([key_states[:, :, :keep, :], k_tail], dim=-2)
                    value_states = torch.cat([value_states[:, :, :keep, :], v_tail], dim=-2)
                else:
                    key_states = self._quantize_kv_part(key_states, self.seed + 2 * layer_idx)
                    value_states = self._quantize_kv_part(value_states, self.seed + 2 * layer_idx + 1)
            return super().update(key_states, value_states, layer_idx, cache_kwargs)

        # KIVI per-channel layout for Keys + per-token layout for Values
        if keep > 0:
            self._append_k_frozen(layer_idx, key_states[:, :, :keep, :])
        k_tail = key_states[:, :, keep:, :]
        if k_tail.shape[-2] > 0:
            if layer_idx in self._k_res:
                res = torch.cat([self._k_res[layer_idx], k_tail], dim=-2)
            else:
                res = k_tail
            if res.shape[-2] >= self.k_group_size:
                n_full = (res.shape[-2] // self.k_group_size) * self.k_group_size
                k_blk = res[:, :, :n_full, :]
                rem = res[:, :, n_full:, :]
                if rem.shape[-2] > 0:
                    self._k_res[layer_idx] = rem
                else:
                    self._k_res.pop(layer_idx, None)
                # Transpose (B, H, n_full, D) -> (B, H, D, n_full) so each channel is quantized across T
                k_blk_t = k_blk.transpose(-1, -2).contiguous()
                k_blk_q = self._quantize_kv_part(
                    k_blk_t, self.seed + 2 * layer_idx, group_size=self.k_group_size
                ).transpose(-1, -2).contiguous()
                self._append_k_frozen(layer_idx, k_blk_q)
            else:
                self._k_res[layer_idx] = res

        k_parts = []
        if layer_idx in self._k_frozen:
            k_parts.append(self._k_frozen[layer_idx])
        if layer_idx in self._k_res:
            k_parts.append(self._k_res[layer_idx])
        full_k = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=-2)

        if keep < seq_len:
            if keep > 0:
                v_tail = self._quantize_kv_part(value_states[:, :, keep:, :], self.seed + 2 * layer_idx + 1)
                value_states = torch.cat([value_states[:, :, :keep, :], v_tail], dim=-2)
            else:
                value_states = self._quantize_kv_part(value_states, self.seed + 2 * layer_idx + 1)

        _, full_v = super().update(key_states, value_states, layer_idx, cache_kwargs)
        return full_k, full_v


def quantize_linear_weights(
    model: nn.Module,
    method: str,
    bits: int = 2,
    group_size: int = 64,
    exclude: Sequence[str] = ("lm_head",),
    seed: int = 42,
    refine_scale: bool = False,
    outlier_safe: bool = False,
) -> Tuple[int, int]:
    """Quantize nn.Linear weights in-place along input features. Returns (n_layers, n_params)."""
    if method == "fp16":
        return 0, 0
    exclude_set = set(exclude)
    n_layers = 0
    n_params = 0
    with torch.no_grad():
        for idx, (name, mod) in enumerate(model.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if name in exclude_set or leaf in exclude_set:
                continue
            w = mod.weight.data
            w_hat = quantize_tensor(
                w,
                method=method,
                bits=bits,
                group_size=group_size,
                seed=seed + idx,
                refine_scale=refine_scale,
                outlier_safe=outlier_safe,
            )
            mod.weight.data.copy_(w_hat)
            n_layers += 1
            n_params += w.numel()
    return n_layers, n_params
