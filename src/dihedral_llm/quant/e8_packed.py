"""Real bit-packed Conway-Sloane E8 Voronoi codec (E8 / 2^b E8) with 0-byte LUT.

Physically packs 8D E8 lattice codewords into exact payload bit budgets:
  - 2-bit: uint16 per 8D block (2.000 payload bpp)
  - 3-bit: 3 x uint8 per 8D block (3.000 payload bpp)
  - 4-bit: int32 per 8D block (4.000 payload bpp)

Paired with an exact RHT activation-folding `PackedE8Linear` module that frees
the original FP16 weights from VRAM and dispatches to fused Triton CUDA kernels
when available (with a vectorized PyTorch fallback for CPU/MPS).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .e8_quant import (
    SCALE_REFINE_MULTS,
    _get_rht_matrix,
    _get_rht_signs,
    _pad_to_multiple,
    nearest_e8,
    rht_forward,
    rht_inverse,
)
from .e8_triton import (
    e8_voronoi_dequant_triton,
    e8_voronoi_gemv_triton,
    triton_available,
)
from .e8p_codec import (
    get_e8_root_tables,
    get_e8p_tables,
    pack_e8p_weight,
    unpack_e8p_weight,
)
from .e8p_cuda import cuda_ext_available, e8p_dequant_t_cuda, e8p_gemv_cuda
from .e8p_triton import e8p_dequant_t_triton, e8p_dequant_triton, e8p_gemv_triton

# Empirically calibrated Voronoi scale factors s_b for z = (x_rot / rms) * s_b
E8_VORONOI_SCALE: Dict[int, float] = {
    2: 0.96,  # ~10.11 dB Gaussian SQNR (+0.74 dB vs rot_scalar)
    3: 1.80,  # ~15.70 dB Gaussian SQNR (+1.27 dB vs rot_scalar)
    4: 3.30,  # ~21.13 dB Gaussian SQNR (+1.54 dB vs rot_scalar)
}

# Unimodular lower-triangular E8 basis (det(B) = 1.0)
E8_BASIS = torch.tensor(
    [
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    ],
    dtype=torch.float32,
)
E8_BASIS_INV = torch.linalg.inv(E8_BASIS.double()).float()
# Half-lattice offset breaks symmetry around the deep hole & boosts 2-bit SQNR by +0.23 dB
E8_OFFSET = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
# Asymmetric tie-breaker guarantees 100% bijectivity across all 2^(8*b) coset codes
E8_TIE_EPS = torch.tensor(
    [1.0e-3, 1.7e-3, 2.3e-3, 3.1e-3, 3.7e-3, 4.1e-3, 4.7e-3, 5.3e-3],
    dtype=torch.float32,
)

_SHRINK_SCHEDULE: Tuple[float, ...] = (0.94, 0.86, 0.78, 0.70, 0.62, 0.54, 0.42)


def _basis_on(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        E8_BASIS.to(device=device),
        E8_BASIS_INV.to(device=device),
        E8_OFFSET.to(device=device),
        E8_TIE_EPS.to(device=device),
    )


def decode_e8_voronoi_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Decode unsigned b-bit E8 Voronoi coset indices (..., 8) to float32 E8+a points."""
    if bits not in (2, 3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")
    if codes.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {codes.shape[-1]}")
    m = float(1 << bits)
    z = codes.float()
    eps = E8_TIE_EPS.to(device=z.device, dtype=torch.float32)

    # Exact sparse multiplication z @ E8_BASIS + E8_OFFSET
    h = 0.5 * z[..., 7]
    w0 = 2.0 * z[..., 0] - z[..., 1] + h + 0.5
    w1 = z[..., 1] - z[..., 2] + h
    w2 = z[..., 2] - z[..., 3] + h
    w3 = z[..., 3] - z[..., 4] + h
    w4 = z[..., 4] - z[..., 5] + h
    w5 = z[..., 5] - z[..., 6] + h
    w6 = z[..., 6] + h
    w7 = h
    w = torch.stack((w0, w1, w2, w3, w4, w5, w6, w7), dim=-1)
    return w - m * nearest_e8(w * (1.0 / m) - eps)


def encode_e8_voronoi_codes(x8: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Snap 8D float vectors to bijective E8 Voronoi coset codes (..., 8) in {0..2^b-1}.

    Returns (codes_int64, decoded_q8_float32) with guaranteed exact decode_e8_voronoi_codes(codes) == q8.
    """
    if bits not in (2, 3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")
    if x8.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {x8.shape[-1]}")
    m = 1 << bits
    _, b_inv, offset, _ = _basis_on(x8.device)
    xf = x8.float()

    q = nearest_e8(xf - offset) + offset
    z = torch.remainder(torch.round(torch.matmul(q - offset, b_inv)).to(torch.int64), m)
    qd = decode_e8_voronoi_codes(z, bits)
    bad = (qd - q).abs().amax(dim=-1) > 1e-4

    for shrink in _SHRINK_SCHEDULE:
        xc = xf * shrink
        qc = nearest_e8(xc - offset) + offset
        zc = torch.remainder(torch.round(torch.matmul(qc - offset, b_inv)).to(torch.int64), m)
        qdc = decode_e8_voronoi_codes(zc, bits)
        ok = (qdc - qc).abs().amax(dim=-1) <= 1e-4
        take = bad & ok
        z = torch.where(take.unsqueeze(-1), zc, z)
        bad = bad & (~ok)

    # Guaranteed fallback: zero codeword is always bijective inside the Voronoi cell
    z = torch.where(bad.unsqueeze(-1), torch.zeros_like(z), z)
    return z, decode_e8_voronoi_codes(z, bits)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack unsigned b-bit integer codes (..., 8) into exact minimal storage dtype.

      - bits=2 -> uint16 (...,)
      - bits=3 -> uint8  (..., 3)
      - bits=4 -> int32  (...,)  [32-bit unsigned bit pattern]
    """
    if bits not in (2, 3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")
    if codes.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {codes.shape[-1]}")
    z = codes.to(torch.int64)
    mask = (1 << bits) - 1
    z = z & mask
    packed = torch.zeros(z.shape[:-1], dtype=torch.int64, device=z.device)
    for i in range(8):
        packed = packed | (z[..., i] << (i * bits))

    if bits == 2:
        return (packed & 0xFFFF).to(torch.uint16)
    if bits == 3:
        b0 = (packed & 0xFF).to(torch.uint8)
        b1 = ((packed >> 8) & 0xFF).to(torch.uint8)
        b2 = ((packed >> 16) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2), dim=-1).contiguous()
    # bits == 4: store 32-bit pattern in signed int32 via two's-complement wrap
    signed = torch.where(packed >= (1 << 31), packed - (1 << 32), packed)
    return signed.to(torch.int32)


def unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack bit-packed codes back into int64 tensor of shape (..., 8) in {0..2^b-1}."""
    if bits not in (2, 3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")
    if bits == 2:
        raw = packed.to(torch.int32).to(torch.int64) & 0xFFFF
    elif bits == 3:
        if packed.shape[-1] != 3:
            raise ValueError(f"Expected last dim == 3 for 3-bit packed codes, got {packed.shape[-1]}")
        b0 = packed[..., 0].to(torch.int64) & 0xFF
        b1 = packed[..., 1].to(torch.int64) & 0xFF
        b2 = packed[..., 2].to(torch.int64) & 0xFF
        raw = b0 | (b1 << 8) | (b2 << 16)
    else:
        raw = packed.to(torch.int64) & 0xFFFFFFFF

    mask = (1 << bits) - 1
    lanes = [(raw >> (i * bits)) & mask for i in range(8)]
    return torch.stack(lanes, dim=-1)


def pack_e8_tensor(
    w: torch.Tensor,
    bits: int = 3,
    group_size: int = 64,
    seed: int = 0,
    refine_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...], int]:
    """Rotate, optionally MSE-refine, encode, and bit-pack tensor rows into E8 Voronoi codes.

    Returns (packed_codes, dequant_scales_fp16, orig_shape, pad).
    `dequant_scales_fp16` satisfies `w_rot_hat = decode(packed) * dequant_scales[..., None]`.
    """
    if group_size % 8 != 0:
        raise ValueError(f"group_size must be a multiple of 8, got {group_size}")
    if bits not in E8_VORONOI_SCALE:
        raise ValueError(f"Unsupported bits={bits}; expected one of {sorted(E8_VORONOI_SCALE)}")

    orig_shape = tuple(w.shape)
    wp, pad = _pad_to_multiple(w.float(), group_size)
    shape = wp.shape
    xr = rht_forward(wp, block_size=group_size, seed=seed)

    xg = xr.reshape(*shape[:-1], shape[-1] // group_size, group_size)
    rms = xg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    s_base = E8_VORONOI_SCALE[bits] / rms

    mults = SCALE_REFINE_MULTS if refine_scale else (1.0,)
    best_codes: Optional[torch.Tensor] = None
    best_deq_scale: Optional[torch.Tensor] = None
    best_mse: Optional[torch.Tensor] = None

    for m in mults:
        s_cand = s_base / m
        z8 = (xg * s_cand).reshape(*xg.shape[:-1], group_size // 8, 8)
        codes8, q8 = encode_e8_voronoi_codes(z8, bits)
        x_hat = q8.reshape(xg.shape) / s_cand
        mse = (xg - x_hat).pow(2).mean(dim=-1, keepdim=True)
        deq_scale = 1.0 / s_cand
        if best_mse is None:
            best_mse = mse
            best_codes = codes8
            best_deq_scale = deq_scale
        else:
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_codes = torch.where(better.unsqueeze(-1), codes8, best_codes)
            best_deq_scale = torch.where(better, deq_scale, best_deq_scale)

    assert best_codes is not None and best_deq_scale is not None
    flat_codes = best_codes.reshape(*shape[:-1], shape[-1] // 8, 8)
    packed = pack_codes(flat_codes, bits).contiguous()
    scales_fp16 = best_deq_scale.squeeze(-1).to(torch.float16).contiguous()
    return packed, scales_fp16, orig_shape, pad


def unpack_e8_tensor(
    packed: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
    orig_shape: Tuple[int, ...],
    pad: int = 0,
    seed: int = 0,
    apply_rht_inverse: bool = True,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Decode bit-packed E8 Voronoi tensor back to float (optionally applying inverse RHT)."""
    codes8 = unpack_codes(packed, bits)
    q8 = decode_e8_voronoi_codes(codes8, bits)
    padded_last = scales.shape[-1] * group_size
    qg = q8.reshape(*scales.shape, group_size)
    xg_hat = qg * scales.float().unsqueeze(-1)
    out = xg_hat.reshape(*orig_shape[:-1], padded_last)
    if apply_rht_inverse:
        out = rht_inverse(out, block_size=group_size, seed=seed)
        if pad:
            out = out[..., :-pad]
    return out.to(out_dtype)


def _to_signed_int32(u64: torch.Tensor) -> torch.Tensor:
    """Store 32-bit unsigned bit pattern in signed torch.int32."""
    u = u64 & 0xFFFFFFFF
    return torch.where(u >= (1 << 31), u - (1 << 32), u).to(torch.int32)


def transpose_pack_for_gpu(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Convert row-major packed weights (N, K8[, 3]) to coalesced GPU layout (0 extra bytes).

      - bits=2: uint16 (K8, N)
      - bits=3: int32  (K8 // 4, 3, N) packing 4 x 24-bit blocks into 3 contiguous 32-bit words
      - bits=4: int32  (K8, N)
    """
    if bits in (2, 4):
        if packed.ndim != 2:
            raise ValueError(f"Expected 2D packed tensor for bits={bits}, got {packed.shape}")
        return packed.transpose(0, 1).contiguous()
    if bits == 3:
        if packed.ndim != 3 or packed.shape[-1] != 3:
            raise ValueError(f"Expected (N, K8, 3) tensor for bits=3, got {packed.shape}")
        n, k8, _ = packed.shape
        if k8 % 4 != 0:
            raise ValueError(f"3-bit coalesced packing requires K8 % 4 == 0, got K8={k8}")
        p = packed.to(torch.int64) & 0xFF
        u = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)  # (N, K8), 24-bit each
        u4 = u.reshape(n, k8 // 4, 4)
        u0, u1, u2, u3 = u4[..., 0], u4[..., 1], u4[..., 2], u4[..., 3]
        w0 = u0 | ((u1 & 0xFF) << 24)
        w1 = (u1 >> 8) | ((u2 & 0xFFFF) << 16)
        w2 = (u2 >> 16) | (u3 << 8)
        words = torch.stack((w0, w1, w2), dim=-1)  # (N, K8//4, 3)
        return _to_signed_int32(words.permute(1, 2, 0)).contiguous()  # (K8//4, 3, N)
    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")


def untranspose_pack_from_gpu(packed_t: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact inverse of transpose_pack_for_gpu back to row-major (N, K8[, 3])."""
    if bits in (2, 4):
        return packed_t.transpose(0, 1).contiguous()
    if bits == 3:
        if packed_t.ndim != 3 or packed_t.shape[1] != 3:
            raise ValueError(f"Expected (K8//4, 3, N) tensor for bits=3, got {packed_t.shape}")
        words = (packed_t.permute(2, 0, 1).to(torch.int64) & 0xFFFFFFFF)  # (N, K8//4, 3)
        w0, w1, w2 = words[..., 0], words[..., 1], words[..., 2]
        u0 = w0 & 0xFFFFFF
        u1 = (w0 >> 24) | ((w1 & 0xFFFF) << 8)
        u2 = (w1 >> 16) | ((w2 & 0xFF) << 16)
        u3 = (w2 >> 8) & 0xFFFFFF
        u = torch.stack((u0, u1, u2, u3), dim=-1).reshape(words.shape[0], -1)  # (N, K8)
        b0 = (u & 0xFF).to(torch.uint8)
        b1 = ((u >> 8) & 0xFF).to(torch.uint8)
        b2 = ((u >> 16) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2), dim=-1).contiguous()
    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")


class PackedE8Linear(nn.Module):
    """Drop-in replacement for nn.Linear storing coalesced bit-packed E8 weights.

    Supports two codecs:
      - codec='e8p' (default): 2 KiB L1-resident E8P / Residual-E8 LUT decode (~15-20x less ALU)
      - codec='voronoi': zero-LUT online Conway-Sloane E8/2^b E8 Voronoi decode

    Applies exact RHT activation folding: y = rht_forward(x) @ W_rot^T (+ bias),
    so the weight matrix is never inverse-rotated during inference.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_weight: torch.Tensor,
        scales: torch.Tensor,
        bits: int,
        group_size: int,
        seed: int = 0,
        pad: int = 0,
        bias: Optional[torch.Tensor] = None,
        packed_aux: Optional[torch.Tensor] = None,
        codec: str = "e8p",
    ) -> None:
        super().__init__()
        if codec not in ("e8p", "voronoi"):
            raise ValueError(f"Unknown codec={codec!r}; expected 'e8p' or 'voronoi'")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.seed = seed
        self.pad = pad
        self.codec = codec
        self.register_buffer("packed_weight", packed_weight.contiguous())
        if packed_aux is not None:
            self.register_buffer("packed_aux", packed_aux.contiguous())
        else:
            self.register_buffer("packed_aux", None)
        self.register_buffer("scales", scales.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float16).contiguous())
        else:
            self.register_buffer("bias", None)
        # Per-instance non-registered caches avoid dict/string allocs on every forward()
        self._cached_q_dev: Optional[torch.device] = None
        self._cached_q_dtype: Optional[torch.dtype] = None
        self._cached_q: Optional[torch.Tensor] = None
        self._cached_lut_dev: Optional[torch.device] = None
        self._cached_lut: Optional[torch.Tensor] = None
        self._cached_root_lut: Optional[torch.Tensor] = None
        self._cached_rht_signs: Optional[torch.Tensor] = None
        self._cached_gemv_max_m: int = 4

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 3,
        group_size: int = 64,
        seed: int = 0,
        refine_scale: bool = True,
        codec: str = "e8p",
        target_device: Optional[torch.device] = None,
    ) -> "PackedE8Linear":
        w_src = linear.weight.data
        orig_w_dev = w_src.device
        if target_device is not None and w_src.device != target_device:
            w_src = w_src.to(device=target_device)
        if codec == "e8p":
            with torch.no_grad():
                primary_t, aux_t, scales_t, _, pad = pack_e8p_weight(
                    w_src,
                    bits=bits,
                    group_size=group_size,
                    seed=seed,
                    refine_scale=refine_scale,
                )
                bias = linear.bias.data if linear.bias is not None else None
                if bias is not None and target_device is not None:
                    bias = bias.to(device=target_device)
            return cls(
                in_features=linear.in_features,
                out_features=linear.out_features,
                packed_weight=primary_t,
                packed_aux=aux_t,
                scales=scales_t,
                bits=bits,
                group_size=group_size,
                seed=seed,
                pad=pad,
                bias=bias,
                codec="e8p",
            )
        if bits == 3 and (group_size % 32 != 0):
            raise ValueError(f"3-bit coalesced packing requires group_size % 32 == 0, got {group_size}")
        with torch.no_grad():
            packed_rm, scales_rm, _, pad = pack_e8_tensor(
                w_src,
                bits=bits,
                group_size=group_size,
                seed=seed,
                refine_scale=refine_scale,
            )
            packed_t = transpose_pack_for_gpu(packed_rm, bits)
            scales_t = scales_rm.transpose(0, 1).contiguous()  # (n_groups, N)
            bias = linear.bias.data if linear.bias is not None else None
            if bias is not None and target_device is not None:
                bias = bias.to(device=target_device)
        _ = orig_w_dev
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            packed_weight=packed_t,
            scales=scales_t,
            bits=bits,
            group_size=group_size,
            seed=seed,
            pad=pad,
            bias=bias,
            codec="voronoi",
        )

    def unpack_weight(
        self, apply_rht_inverse: bool = True, out_dtype: torch.dtype = torch.float16
    ) -> torch.Tensor:
        """Unpack stored coalesced weights back to float (N, K)."""
        if self.codec == "e8p":
            return unpack_e8p_weight(
                self.packed_weight,
                self.packed_aux,
                self.scales,
                bits=self.bits,
                group_size=self.group_size,
                orig_shape=(self.out_features, self.in_features),
                pad=self.pad,
                seed=self.seed,
                apply_rht_inverse=apply_rht_inverse,
                out_dtype=out_dtype,
            )
        packed_rm = untranspose_pack_from_gpu(self.packed_weight, self.bits)
        scales_rm = self.scales.transpose(0, 1).contiguous()
        return unpack_e8_tensor(
            packed_rm,
            scales_rm,
            bits=self.bits,
            group_size=self.group_size,
            orig_shape=(self.out_features, self.in_features),
            pad=self.pad,
            seed=self.seed,
            apply_rht_inverse=apply_rht_inverse,
            out_dtype=out_dtype,
        )

    def memory_bytes(self, include_bias: bool = True) -> int:
        total = self.packed_weight.numel() * self.packed_weight.element_size()
        if self.packed_aux is not None:
            total += self.packed_aux.numel() * self.packed_aux.element_size()
        total += self.scales.numel() * self.scales.element_size()
        if include_bias and self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def effective_bpp(self) -> float:
        return 8.0 * self.memory_bytes(include_bias=False) / (self.out_features * self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xp = F.pad(x, (0, self.pad)) if self.pad else x

        # Fast path 1: shared-memory LUT CUDA C++ extension (fuses 64-pt RHT directly into GEMV!)
        if (
            xp.is_cuda
            and self.codec == "e8p"
            and xp.dtype in (torch.float16, torch.bfloat16)
            and cuda_ext_available()
        ):
            if self._cached_lut is None or self._cached_lut_dev != xp.device:
                _, _, self._cached_lut, _ = get_e8p_tables(xp.device)
                _, self._cached_root_lut, _ = get_e8_root_tables(xp.device)
                self._cached_rht_signs = _get_rht_signs(
                    self.group_size, self.seed, xp.device, torch.float32
                ).contiguous()
                self._cached_gemv_max_m = 1 if torch.cuda.get_device_capability(xp.device)[0] >= 8 else 4
                self._cached_lut_dev = xp.device
            m = xp.reshape(-1, xp.shape[-1]).shape[0]
            if m <= 8 and self.group_size == 64:
                return e8p_gemv_cuda(
                    xp,
                    self.packed_weight,
                    self.packed_aux,
                    self.scales,
                    bits=self.bits,
                    group_size=self.group_size,
                    bias=self.bias,
                    lut_packed=self._cached_lut,
                    root_lut_packed=self._cached_root_lut,
                    rht_signs=self._cached_rht_signs,
                ).to(orig_dtype)
            # Pre-rotate x for M > 8 (prefill) or non-64 group_size
            if self._cached_q is None or self._cached_q_dev != xp.device or self._cached_q_dtype != xp.dtype:
                self._cached_q, _ = _get_rht_matrix(self.group_size, self.seed, xp.device, xp.dtype)
                self._cached_q_dev = xp.device
                self._cached_q_dtype = xp.dtype
            orig_s = xp.shape
            x_rot = torch.matmul(
                xp.reshape(*orig_s[:-1], orig_s[-1] // self.group_size, self.group_size),
                self._cached_q,
            ).reshape(orig_s)
            if m <= 8 and self.group_size == 64:
                return e8p_gemv_cuda(
                    x_rot,
                    self.packed_weight,
                    self.packed_aux,
                    self.scales,
                    bits=self.bits,
                    group_size=self.group_size,
                    bias=self.bias,
                    lut_packed=self._cached_lut,
                    root_lut_packed=self._cached_root_lut,
                    rht_signs=None,
                ).to(orig_dtype)
            w_rot_t = e8p_dequant_t_cuda(
                self.packed_weight,
                self.packed_aux,
                self.scales,
                bits=self.bits,
                group_size=self.group_size,
                out_dtype=x_rot.dtype,
                lut_packed=self._cached_lut,
                root_lut_packed=self._cached_root_lut,
            )
            out = torch.matmul(x_rot, w_rot_t)
            if self.bias is not None:
                out = out + self.bias.to(x_rot.dtype)
            return out.to(orig_dtype)

        if xp.is_cuda and xp.dtype in (torch.float16, torch.bfloat16):
            if self._cached_q is None or self._cached_q_dev != xp.device or self._cached_q_dtype != xp.dtype:
                self._cached_q, _ = _get_rht_matrix(
                    self.group_size, self.seed, xp.device, xp.dtype
                )
                self._cached_q_dev = xp.device
                self._cached_q_dtype = xp.dtype
            orig_s = xp.shape
            xb = xp.reshape(*orig_s[:-1], orig_s[-1] // self.group_size, self.group_size)
            x_rot = torch.matmul(xb, self._cached_q).reshape(orig_s)
        else:
            x_rot = rht_forward(xp, block_size=self.group_size, seed=self.seed, keep_dtype=x.is_cuda)

        if x_rot.is_cuda and triton_available():
            m = x_rot.reshape(-1, x_rot.shape[-1]).shape[0]
            if self.codec == "e8p":
                if self._cached_lut is None or self._cached_lut_dev != x_rot.device:
                    _, _, self._cached_lut, _ = get_e8p_tables(x_rot.device)
                    _, self._cached_root_lut, _ = get_e8_root_tables(x_rot.device)
                    # On Ampere+ high-SM GPUs (A100/H100, cc >= 8.0), coalesced dequant_t + cuBLAS
                    # Tensor Cores is ~3x faster than batched GEMV even at M=2..4; keep M<=4 for T4.
                    self._cached_gemv_max_m = 1 if torch.cuda.get_device_capability(x_rot.device)[0] >= 8 else 4
                    self._cached_lut_dev = x_rot.device
                if m <= self._cached_gemv_max_m:
                    out = e8p_gemv_triton(
                        x_rot,
                        self.packed_weight,
                        self.packed_aux,
                        self.scales,
                        bits=self.bits,
                        group_size=self.group_size,
                        bias=self.bias,
                        lut_packed=self._cached_lut,
                        root_lut_packed=self._cached_root_lut,
                    )
                    return out.to(orig_dtype)
                # M > gemv_max_m: coalesced (K, N) Triton dequant -> cuBLAS Tensor Cores
                w_rot_t = e8p_dequant_t_triton(
                    self.packed_weight,
                    self.packed_aux,
                    self.scales,
                    bits=self.bits,
                    group_size=self.group_size,
                    out_dtype=x_rot.dtype,
                    lut_packed=self._cached_lut,
                    root_lut_packed=self._cached_root_lut,
                )
                out = torch.matmul(x_rot, w_rot_t)
                if self.bias is not None:
                    out = out + self.bias.to(x_rot.dtype)
                return out.to(orig_dtype)
            if m <= 16:
                out = e8_voronoi_gemv_triton(
                    x_rot,
                    self.packed_weight,
                    self.scales,
                    bits=self.bits,
                    group_size=self.group_size,
                    bias=self.bias,
                )
                return out.to(orig_dtype)
            w_rot = e8_voronoi_dequant_triton(
                self.packed_weight,
                self.scales,
                bits=self.bits,
                group_size=self.group_size,
                out_dtype=x_rot.dtype,
            )
            bias = self.bias.to(x_rot.dtype) if self.bias is not None else None
            return F.linear(x_rot, w_rot, bias).to(orig_dtype)

        w_rot = self.unpack_weight(apply_rht_inverse=False, out_dtype=x_rot.dtype)
        bias = self.bias.to(x_rot.dtype) if self.bias is not None else None
        return F.linear(x_rot, w_rot, bias).to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, codec={self.codec!r}, "
            f"bpp={self.effective_bpp():.2f}"
        )


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _sibling_seed_key(name: str) -> str:
    """Group sibling Q/K/V and Gate/Up projections under a shared RHT seed so they fuse cleanly."""
    parts = name.rsplit(".", 1)
    if len(parts) == 2:
        parent, leaf = parts
        if leaf in ("q_proj", "k_proj", "v_proj"):
            return f"{parent}.__qkv__"
        if leaf in ("gate_proj", "up_proj"):
            return f"{parent}.__gate_up__"
    return name


def _is_standard_rmsnorm(norm: Optional[nn.Module]) -> bool:
    if norm is None or not hasattr(norm, "weight") or norm.weight is None:
        return False
    if getattr(norm, "bias", None) is not None:
        return False
    cls_name = type(norm).__name__.lower()
    # Gemma RMSNorm computes (1 + weight), not weight; skip folding for Gemma-style norms.
    if "gemma" in cls_name:
        return False
    return "rms" in cls_name and norm.weight.ndim == 1


def fold_rmsnorm_into_linears(model: nn.Module) -> list[str]:
    """Exactly fold pre-attention & pre-MLP RMSNorm weights into downstream nn.Linear projections.

    Uses the exact identity RMSNorm(x; gamma) @ W^T + b == RMSNorm(x; 1) @ (W * gamma)^T + b.
    Eliminates 1000x-5000x gauge-symmetry weight spikes (e.g. Llama-3.3-70B layer 0/33 weights
    of 92-125 paired with gamma ~ 1e-5) with zero runtime overhead and zero extra bytes.
    """
    if getattr(model, "_dihedral_folded_norms", None):
        return list(getattr(model, "_dihedral_folded_norms"))

    layers = None
    prefix = ""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
        prefix = "model.layers"
    if layers is None:
        return []

    folded_norms: list[str] = []
    with torch.no_grad():
        for i, layer in enumerate(layers):
            in_norm = getattr(layer, "input_layernorm", None)
            attn = getattr(layer, "self_attn", None)
            if _is_standard_rmsnorm(in_norm) and attn is not None:
                projs = [getattr(attn, n, None) for n in ("q_proj", "k_proj", "v_proj")]
                if all(isinstance(p, nn.Linear) for p in projs):
                    g = in_norm.weight.data.float()
                    for p in projs:
                        assert isinstance(p, nn.Linear)
                        if p.weight.shape[1] == g.shape[0]:
                            p.weight.data.copy_((p.weight.data.float() * g.unsqueeze(0)).to(p.weight.dtype))
                    in_norm.weight.data.fill_(1.0)
                    folded_norms.append(f"{prefix}.{i}.input_layernorm")

            post_norm = getattr(layer, "post_attention_layernorm", None)
            mlp = getattr(layer, "mlp", None)
            if _is_standard_rmsnorm(post_norm) and mlp is not None:
                g = post_norm.weight.data.float()
                dense_projs = [getattr(mlp, n, None) for n in ("gate_proj", "up_proj")]
                if all(isinstance(p, nn.Linear) for p in dense_projs):
                    for p in dense_projs:
                        assert isinstance(p, nn.Linear)
                        if p.weight.shape[1] == g.shape[0]:
                            p.weight.data.copy_((p.weight.data.float() * g.unsqueeze(0)).to(p.weight.dtype))
                    post_norm.weight.data.fill_(1.0)
                    folded_norms.append(f"{prefix}.{i}.post_attention_layernorm")
                else:
                    experts = getattr(mlp, "experts", None)
                    router = getattr(mlp, "gate", None)
                    if router is None:
                        router = getattr(mlp, "router", None)
                    if isinstance(experts, (nn.ModuleList, nn.ModuleDict)) and len(experts) > 0 and isinstance(router, nn.Linear):
                        exp_list = list(experts.values()) if isinstance(experts, nn.ModuleDict) else list(experts)
                        consumers: list[nn.Linear] = [router]
                        ok = router.weight.shape[1] == g.shape[0]
                        for exp in exp_list:
                            # Skip fused 3D tensor expert layouts (e.g., gate_up_proj Parameter)
                            if isinstance(getattr(exp, "gate_up_proj", None), nn.Parameter):
                                ok = False
                                break
                            gp = getattr(exp, "gate_proj", None)
                            up = getattr(exp, "up_proj", None)
                            if not (isinstance(gp, nn.Linear) and isinstance(up, nn.Linear)):
                                ok = False
                                break
                            if gp.weight.shape[1] != g.shape[0] or up.weight.shape[1] != g.shape[0]:
                                ok = False
                                break
                            consumers.extend((gp, up))
                        if ok:
                            for shared_attr in ("shared_expert", "shared_experts"):
                                se = getattr(mlp, shared_attr, None)
                                if se is not None:
                                    for leaf in ("gate_proj", "up_proj"):
                                        sp = getattr(se, leaf, None)
                                        if isinstance(sp, nn.Linear) and sp.weight.shape[1] == g.shape[0]:
                                            consumers.append(sp)
                                        elif sp is not None:
                                            ok = False
                            seg = getattr(mlp, "shared_expert_gate", None)
                            if isinstance(seg, nn.Linear):
                                if seg.weight.shape[1] == g.shape[0]:
                                    consumers.append(seg)
                                else:
                                    ok = False
                        if ok:
                            for p in consumers:
                                p.weight.data.copy_((p.weight.data.float() * g.unsqueeze(0)).to(p.weight.dtype))
                            post_norm.weight.data.fill_(1.0)
                            folded_norms.append(f"{prefix}.{i}.post_attention_layernorm")

    if folded_norms:
        setattr(model, "_dihedral_folded_norms", folded_norms)
    return folded_norms


class _PackedLayerMap(dict):
    """Dict of dotted_name -> PackedE8Linear carrying optional folded RMSNorm paths."""

    def __init__(self, *args, folded_norms: Sequence[str] = (), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.folded_norms: list[str] = list(folded_norms)


def pack_model_linear_weights(
    model: nn.Module,
    bits: int = 3,
    group_size: int = 64,
    exclude: Sequence[str] = ("lm_head", "router", "gate", "shared_expert_gate"),
    seed: int = 42,
    refine_scale: bool = True,
    codec: str = "e8p",
    target_device: Optional[torch.device] = None,
    verbose: bool = False,
    fuse_projections: bool = False,
    fold_rmsnorm: bool = True,
) -> Dict[str, float]:
    """Replace eligible nn.Linear layers in-place with real bit-packed PackedE8Linear.

    When `target_device` is set (e.g. `cuda:0` for an 8B model loaded on CPU), each layer is
    encoded on `target_device`, its FP16 copy is dropped immediately, and remaining small
    modules (embeddings, norms, lm_head) are moved to `target_device` at the end.
    """
    import time

    folded_norms = fold_rmsnorm_into_linears(model) if fold_rmsnorm else []

    exclude_set = set(exclude)
    targets = []
    for idx, (name, mod) in enumerate(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if name in exclude_set or leaf in exclude_set:
            continue
        targets.append((idx, name, mod))

    n_total = len(targets)
    n_params = 0
    fp16_bytes = 0
    packed_bytes = 0
    shared_seeds: Dict[str, int] = {}
    t0 = time.perf_counter()
    for step, (idx, name, mod) in enumerate(targets, 1):
        n_el = mod.weight.numel()
        n_params += n_el
        fp16_bytes += n_el * 2 + (mod.bias.numel() * 2 if mod.bias is not None else 0)
        if fuse_projections or codec == "e8p":
            s_key = _sibling_seed_key(name)
            layer_seed = shared_seeds.setdefault(s_key, seed + idx)
        else:
            layer_seed = seed + idx
        packed_mod = PackedE8Linear.from_linear(
            mod,
            bits=bits,
            group_size=group_size,
            seed=layer_seed,
            refine_scale=refine_scale,
            codec=codec,
            target_device=target_device,
        )
        packed_bytes += packed_mod.memory_bytes(include_bias=True)
        _set_submodule(model, name, packed_mod)
        if verbose and (step % 32 == 0 or step == n_total):
            print(
                f"  Packing {codec}_{bits}b: {step}/{n_total} layers "
                f"({time.perf_counter() - t0:.1f}s)...",
                flush=True,
            )

    if target_device is not None:
        model.to(target_device)

    fusion_stats: Dict[str, float] = {}
    if fuse_projections and codec == "e8p":
        from .e8_fused import fuse_packed_transformer_projections

        fusion_stats = fuse_packed_transformer_projections(model)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    fp16_mb = fp16_bytes / (1024.0 * 1024.0)
    packed_mb = packed_bytes / (1024.0 * 1024.0)
    ratio = (fp16_bytes / max(packed_bytes, 1)) if n_params else 1.0
    eff_bpp = (8.0 * packed_bytes / max(n_params, 1)) if n_params else 16.0
    out_stats: Dict[str, float] = {
        "n_layers": float(len(targets)),
        "n_params": float(n_params),
        "fp16_mb": round(fp16_mb, 2),
        "packed_mb": round(packed_mb, 2),
        "compression_ratio": round(ratio, 3),
        "effective_bpp": round(eff_bpp, 3),
        "folded_norms": float(len(folded_norms)),
    }
    out_stats.update(fusion_stats)
    return out_stats


def extract_submodules(model: nn.Module, names: Sequence[str]) -> Dict[str, nn.Module]:
    """Return a dict mapping dotted module paths to their current submodule objects."""
    by_name = dict(model.named_modules())
    extracted: Dict[str, nn.Module] = {}
    for name in names:
        if name not in by_name:
            raise KeyError(f"Submodule {name!r} not found in model")
        extracted[name] = by_name[name]
    return extracted


def install_submodules(
    model: nn.Module,
    layer_map: Dict[str, nn.Module],
    target_device: Optional[torch.device] = None,
    folded_norms: Optional[Sequence[str]] = None,
) -> None:
    """Install a mapping of dotted module paths into `model` in-place, optionally moving to device.

    Automatically resets folded RMSNorm weights to 1.0 when installing a bundle packed with
    `fold_rmsnorm=True` (via `load_packed_e8_layers` or explicit `folded_norms`).
    """
    for name, mod in layer_map.items():
        if target_device is not None:
            mod.to(target_device)
        _set_submodule(model, name, mod)

    norms_to_reset = (
        list(folded_norms)
        if folded_norms is not None
        else list(getattr(layer_map, "folded_norms", ()))
    )
    if norms_to_reset:
        by_name = dict(model.named_modules())
        norm_dev = target_device if target_device is not None else torch.device("cpu")
        with torch.no_grad():
            for norm_name in norms_to_reset:
                norm_mod = by_name.get(norm_name)
                if norm_mod is not None and hasattr(norm_mod, "weight") and norm_mod.weight is not None:
                    if norm_mod.weight.is_meta:
                        norm_mod.weight = nn.Parameter(
                            torch.ones(norm_mod.weight.shape, dtype=norm_mod.weight.dtype, device=norm_dev),
                            requires_grad=False,
                        )
                    else:
                        norm_mod.weight.data.fill_(1.0)
        setattr(model, "_dihedral_folded_norms", norms_to_reset)


def save_packed_e8_layers(
    model: nn.Module,
    out_dir: str,
    metadata: Optional[Dict[str, object]] = None,
    save_non_linear: bool = False,
) -> Dict[str, object]:
    """Save only the PackedE8Linear layers of `model` to a compact safetensors bundle + manifest.

    Uses zero-copy `uint16 -> int16` view for universal safetensors compatibility across versions.
    Falls back to `torch.save` only if `safetensors` is unavailable.
    """
    import json
    from pathlib import Path

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    layers_meta: Dict[str, Dict[str, object]] = {}
    total_bytes = 0

    for name, mod in model.named_modules():
        if not isinstance(mod, PackedE8Linear):
            continue
        pw = mod.packed_weight.detach().cpu().contiguous()
        weight_is_uint16 = pw.dtype == torch.uint16
        tensors[f"{name}.packed_weight"] = pw.view(torch.int16) if weight_is_uint16 else pw
        total_bytes += pw.numel() * pw.element_size()

        has_aux = mod.packed_aux is not None
        if has_aux and mod.packed_aux is not None:
            pa = mod.packed_aux.detach().cpu().contiguous()
            tensors[f"{name}.packed_aux"] = pa
            total_bytes += pa.numel() * pa.element_size()

        sc = mod.scales.detach().cpu().contiguous()
        tensors[f"{name}.scales"] = sc
        total_bytes += sc.numel() * sc.element_size()

        has_bias = mod.bias is not None
        if has_bias and mod.bias is not None:
            bi = mod.bias.detach().cpu().contiguous()
            tensors[f"{name}.bias"] = bi
            total_bytes += bi.numel() * bi.element_size()

        layers_meta[name] = {
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "bits": int(mod.bits),
            "group_size": int(mod.group_size),
            "seed": int(mod.seed),
            "pad": int(mod.pad),
            "codec": str(mod.codec),
            "has_aux": has_aux,
            "has_bias": has_bias,
            "weight_is_uint16": weight_is_uint16,
        }

    if not layers_meta:
        raise ValueError("No PackedE8Linear layers found to save.")

    try:
        from safetensors.torch import save_file

        weights_file = "e8p_layers.safetensors"
        save_file(tensors, str(out_path / weights_file))
        fmt = "safetensors"
    except ImportError:
        weights_file = "e8p_layers.pt"
        torch.save(tensors, str(out_path / weights_file))
        fmt = "torch"

    non_linear_file: Optional[str] = None
    if save_non_linear:
        packed_prefixes = tuple(f"{n}." for n in layers_meta.keys())
        non_linear_tensors: Dict[str, torch.Tensor] = {}
        seen_data_ptrs = set()
        for pname, param in model.named_parameters():
            if pname.startswith(packed_prefixes):
                continue
            t = param.detach().cpu().contiguous()
            # Avoid safetensors shared-memory error when tie_word_embeddings is True
            if t.data_ptr() in seen_data_ptrs:
                t = t.clone()
            seen_data_ptrs.add(t.data_ptr())
            non_linear_tensors[pname] = t
        if non_linear_tensors:
            if fmt == "safetensors":
                from safetensors.torch import save_file as _save_nl

                non_linear_file = "non_linear.safetensors"
                _save_nl(non_linear_tensors, str(out_path / non_linear_file))
            else:
                non_linear_file = "non_linear.pt"
                torch.save(non_linear_tensors, str(out_path / non_linear_file))

    folded_norms = list(getattr(model, "_dihedral_folded_norms", ()))
    meta_out = dict(metadata or {})
    if folded_norms:
        meta_out["rmsnorm_folded"] = True
        meta_out["n_folded_norms"] = len(folded_norms)
    manifest: Dict[str, object] = {
        "version": 1,
        "format": fmt,
        "weights_file": weights_file,
        "non_linear_file": non_linear_file,
        "n_layers": len(layers_meta),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "rmsnorm_folded": bool(folded_norms),
        "folded_norms": folded_norms,
        "metadata": meta_out,
        "layers": layers_meta,
    }
    (out_path / "e8p_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_packed_e8_layers(
    in_dir: str,
    device: str | torch.device = "cpu",
) -> Tuple[Dict[str, PackedE8Linear], Dict[str, object]]:
    """Load a compact PackedE8Linear bundle saved by `save_packed_e8_layers`."""
    import json
    from pathlib import Path

    in_path = Path(in_dir)
    manifest = json.loads((in_path / "e8p_manifest.json").read_text(encoding="utf-8"))
    fmt = str(manifest.get("format", "safetensors"))
    dev = torch.device(device)

    weight_files_raw = manifest.get("weights_files")
    if isinstance(weight_files_raw, list) and len(weight_files_raw) > 0:
        weight_paths = [str(in_path / str(wf)) for wf in weight_files_raw]
    else:
        weight_paths = [str(in_path / str(manifest["weights_file"]))]

    tensors: Dict[str, torch.Tensor] = {}
    if fmt == "safetensors":
        from safetensors.torch import load_file

        for wp in weight_paths:
            tensors.update(load_file(wp, device=str(dev)))
    else:
        for wp in weight_paths:
            tensors.update(torch.load(wp, map_location=dev, weights_only=True))

    layers_meta = manifest["layers"]
    layer_map: Dict[str, PackedE8Linear] = _PackedLayerMap(
        folded_norms=manifest.get("folded_norms", ())
    )
    for name, spec in layers_meta.items():
        pw = tensors[f"{name}.packed_weight"]
        if spec.get("weight_is_uint16"):
            pw = pw.view(torch.uint16)
        pa = tensors[f"{name}.packed_aux"] if spec.get("has_aux") else None
        sc = tensors[f"{name}.scales"]
        bi = tensors[f"{name}.bias"] if spec.get("has_bias") else None
        mod = PackedE8Linear(
            in_features=int(spec["in_features"]),
            out_features=int(spec["out_features"]),
            packed_weight=pw,
            packed_aux=pa,
            scales=sc,
            bits=int(spec["bits"]),
            group_size=int(spec["group_size"]),
            seed=int(spec["seed"]),
            pad=int(spec["pad"]),
            bias=bi,
            codec=str(spec["codec"]),
        ).to(dev)
        layer_map[name] = mod

    return layer_map, manifest


def _assign_param_by_name(model: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
    parts = dotted_name.split(".")
    parent: nn.Module = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    attr = parts[-1]
    setattr(parent, attr, nn.Parameter(tensor, requires_grad=False))


def _materialize_meta_buffers(model: nn.Module, config: Any) -> None:
    """Recompute non-persistent buffers (such as rotary_emb.inv_freq) initialized on meta device."""
    for _, mod in model.named_modules():
        meta_bufs = [bname for bname, buf in mod.named_buffers(recurse=False) if buf is not None and buf.is_meta]
        if not meta_bufs:
            continue
        if hasattr(mod, "rope_init_fn") and callable(mod.rope_init_fn):
            inv_freq, attn_scaling = mod.rope_init_fn(config, device=torch.device("cpu"))
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq = inv_freq
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attn_scaling
            continue
        for bname in meta_bufs:
            buf = mod._buffers[bname]
            if buf is not None and buf.is_meta:
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")


def _extract_non_linear_from_source(
    base_model: str,
    needed_keys: Sequence[str],
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Load ONLY the needed non-linear tensors (~2-4 GB) without downloading the full 140 GB model."""
    import json
    from pathlib import Path
    from safetensors import safe_open

    needed_set = set(needed_keys)
    found: Dict[str, torch.Tensor] = {}
    base_path = Path(base_model)
    is_local = base_path.is_dir()

    def _resolve_file(filename: str) -> Optional[str]:
        if is_local:
            p = base_path / filename
            return str(p) if p.is_file() else None
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(
                repo_id=base_model,
                filename=filename,
                token=token,
                cache_dir=cache_dir,
            )
        except Exception:
            return None

    index_file = _resolve_file("model.safetensors.index.json")
    if index_file:
        index = json.loads(Path(index_file).read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = index.get("weight_map", {})
        shard_to_keys: Dict[str, list[str]] = {}
        for k in needed_set:
            shard = weight_map.get(k)
            if shard:
                shard_to_keys.setdefault(shard, []).append(k)
        for shard, keys in shard_to_keys.items():
            shard_path = _resolve_file(shard)
            if not shard_path:
                raise FileNotFoundError(f"Could not resolve safetensors shard {shard!r} from {base_model!r}")
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                avail = set(f.keys())
                for k in keys:
                    if k in avail:
                        found[k] = f.get_tensor(k)
    else:
        single_file = _resolve_file("model.safetensors")
        if not single_file:
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor model.safetensors found for {base_model!r}"
            )
        with safe_open(single_file, framework="pt", device="cpu") as f:
            avail = set(f.keys())
            for k in needed_set:
                if k in avail:
                    found[k] = f.get_tensor(k)

    return found


def load_packed_causal_lm(
    base_model: str,
    packed_dir: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    fuse: bool = True,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Fast, low-RAM CausalLM loader for pre-packed Dihedral-E8 bundles.

    Builds the HuggingFace architecture skeleton on `meta` device (0 bytes RAM), installs
    pre-packed `PackedE8Linear` layers, and loads ONLY the non-linear weights (~4 GB for 70B:
    `embed_tokens`, `lm_head`, and `norm` layers) from `non_linear.safetensors` or by reading
    ONLY the 1-2 required shards of `base_model` — completely avoiding the 140 GB FP16 download
    so 70B boots cleanly even on a 48 GB A40 pod with 48 GB host RAM.
    """
    import hashlib
    from pathlib import Path
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(base_model, token=token)
    with torch.device("meta"):
        try:
            model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype)
    model.eval()

    layers, manifest = load_packed_e8_layers(packed_dir, device="cpu")
    install_submodules(model, layers, target_device=torch.device("cpu"))

    meta_params = [name for name, p in model.named_parameters() if p.is_meta]
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
    needed_keys = [
        k for k in meta_params if not (tie_emb and k == "lm_head.weight" and "model.embed_tokens.weight" in meta_params)
    ]

    non_linear_source = "none"
    loaded_tensors: Dict[str, torch.Tensor] = {}

    if needed_keys:
        packed_path = Path(packed_dir)
        nl_name = manifest.get("non_linear_file") or "non_linear.safetensors"
        bundled_nl = packed_path / str(nl_name)

        safe_tag = hashlib.sha256(f"{base_model}:{str(dtype)}".encode("utf-8")).hexdigest()[:12]
        cached_nl = (Path(cache_dir) / f"non_linear_{safe_tag}.safetensors") if cache_dir else None

        if bundled_nl.is_file():
            if bundled_nl.suffix == ".safetensors":
                from safetensors.torch import load_file as _load_nl

                loaded_tensors = _load_nl(str(bundled_nl), device="cpu")
            else:
                loaded_tensors = torch.load(str(bundled_nl), map_location="cpu", weights_only=True)
            non_linear_source = str(bundled_nl)
        elif cached_nl is not None and cached_nl.is_file():
            from safetensors.torch import load_file as _load_nl

            cand = _load_nl(str(cached_nl), device="cpu")
            if all(k in cand for k in needed_keys):
                loaded_tensors = cand
                non_linear_source = str(cached_nl)

        missing_now = [k for k in needed_keys if k not in loaded_tensors]
        if missing_now:
            extracted = _extract_non_linear_from_source(
                base_model=base_model,
                needed_keys=missing_now,
                token=token,
                cache_dir=cache_dir,
            )
            loaded_tensors.update(extracted)
            non_linear_source = f"selective_shards:{base_model}"
            if cached_nl is not None and all(k in loaded_tensors for k in needed_keys):
                from safetensors.torch import save_file as _save_nl

                cached_nl.parent.mkdir(parents=True, exist_ok=True)
                to_cache = {k: loaded_tensors[k].to(dtype=dtype).contiguous() for k in needed_keys}
                _save_nl(to_cache, str(cached_nl))

        for k in needed_keys:
            if k not in loaded_tensors:
                raise KeyError(f"Missing non-linear parameter {k!r} when loading packed model {base_model!r}")
            _assign_param_by_name(model, k, loaded_tensors[k].to(dtype=dtype).contiguous())

        if tie_emb and hasattr(model, "tie_weights"):
            model.tie_weights()

    _materialize_meta_buffers(model, cfg)

    leftover_meta = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b is not None and b.is_meta
    ]
    if leftover_meta:
        raise RuntimeError(f"Unresolved meta tensors after fast packed load: {leftover_meta[:8]}")

    fused_stats: Dict[str, float] = {}
    if fuse:
        from .e8_fused import fuse_packed_transformer_projections

        fused_stats = fuse_packed_transformer_projections(model)

    target_dev = torch.device(device)
    model.to(target_dev)
    model.eval()
    return model, {
        "manifest": manifest,
        "fusion": fused_stats,
        "non_linear_source": non_linear_source,
        "bits": int(manifest.get("metadata", {}).get("bits", 4)),
    }
