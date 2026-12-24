"""Fused Triton kernels for zero-LUT bit-packed Conway-Sloane E8 Voronoi quantization.

All decoding happens purely in GPU registers with zero lookup tables and zero shared memory:
  - 2-bit: uint16 per 8D block (2.000 payload bpp)
  - 3-bit: 3 x uint8 per 8D block (3.000 payload bpp)
  - 4-bit: int32 per 8D block (4.000 payload bpp)

Unimodular E8 basis B (det(B) = 1.0) + half-lattice offset a = (0.5, 0, ..., 0)
+ asymmetric tie-breaker EPS ensures 100% bijectivity across all 2^(8*b) coset codes.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - Triton is optional (CPU/MPS fallback in e8_packed)
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_available() -> bool:
    """Return True when Triton and a CUDA device are both available."""
    return bool(HAS_TRITON and torch.cuda.is_available())


if HAS_TRITON:

    @triton.jit
    def _nearest_d8_8(x0, x1, x2, x3, x4, x5, x6, x7):
        """Exact Conway-Sloane O(8) nearest point in D8 using pure register scalar ops."""
        r0 = tl.extra.cuda.libdevice.rint(x0)
        r1 = tl.extra.cuda.libdevice.rint(x1)
        r2 = tl.extra.cuda.libdevice.rint(x2)
        r3 = tl.extra.cuda.libdevice.rint(x3)
        r4 = tl.extra.cuda.libdevice.rint(x4)
        r5 = tl.extra.cuda.libdevice.rint(x5)
        r6 = tl.extra.cuda.libdevice.rint(x6)
        r7 = tl.extra.cuda.libdevice.rint(x7)

        d0 = x0 - r0
        d1 = x1 - r1
        d2 = x2 - r2
        d3 = x3 - r3
        d4 = x4 - r4
        d5 = x5 - r5
        d6 = x6 - r6
        d7 = x7 - r7

        s = r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7
        # Exact parity check: s - 2 * floor(s * 0.5) > 0.5
        odd = (s - 2.0 * tl.floor(s * 0.5)) > 0.5

        # Branchless 7-step tournament to find argmax |d_i|
        best_a = tl.abs(d0)
        best_i = tl.zeros_like(best_a)
        best_s = tl.where(d0 >= 0.0, 1.0, -1.0)

        a1 = tl.abs(d1)
        take1 = a1 > best_a
        best_a = tl.where(take1, a1, best_a)
        best_i = tl.where(take1, 1.0, best_i)
        best_s = tl.where(take1, tl.where(d1 >= 0.0, 1.0, -1.0), best_s)

        a2 = tl.abs(d2)
        take2 = a2 > best_a
        best_a = tl.where(take2, a2, best_a)
        best_i = tl.where(take2, 2.0, best_i)
        best_s = tl.where(take2, tl.where(d2 >= 0.0, 1.0, -1.0), best_s)

        a3 = tl.abs(d3)
        take3 = a3 > best_a
        best_a = tl.where(take3, a3, best_a)
        best_i = tl.where(take3, 3.0, best_i)
        best_s = tl.where(take3, tl.where(d3 >= 0.0, 1.0, -1.0), best_s)

        a4 = tl.abs(d4)
        take4 = a4 > best_a
        best_a = tl.where(take4, a4, best_a)
        best_i = tl.where(take4, 4.0, best_i)
        best_s = tl.where(take4, tl.where(d4 >= 0.0, 1.0, -1.0), best_s)

        a5 = tl.abs(d5)
        take5 = a5 > best_a
        best_a = tl.where(take5, a5, best_a)
        best_i = tl.where(take5, 5.0, best_i)
        best_s = tl.where(take5, tl.where(d5 >= 0.0, 1.0, -1.0), best_s)

        a6 = tl.abs(d6)
        take6 = a6 > best_a
        best_a = tl.where(take6, a6, best_a)
        best_i = tl.where(take6, 6.0, best_i)
        best_s = tl.where(take6, tl.where(d6 >= 0.0, 1.0, -1.0), best_s)

        a7 = tl.abs(d7)
        take7 = a7 > best_a
        best_i = tl.where(take7, 7.0, best_i)
        best_s = tl.where(take7, tl.where(d7 >= 0.0, 1.0, -1.0), best_s)

        r0 = tl.where(odd & (best_i == 0.0), r0 + best_s, r0)
        r1 = tl.where(odd & (best_i == 1.0), r1 + best_s, r1)
        r2 = tl.where(odd & (best_i == 2.0), r2 + best_s, r2)
        r3 = tl.where(odd & (best_i == 3.0), r3 + best_s, r3)
        r4 = tl.where(odd & (best_i == 4.0), r4 + best_s, r4)
        r5 = tl.where(odd & (best_i == 5.0), r5 + best_s, r5)
        r6 = tl.where(odd & (best_i == 6.0), r6 + best_s, r6)
        r7 = tl.where(odd & (best_i == 7.0), r7 + best_s, r7)
        return r0, r1, r2, r3, r4, r5, r6, r7

    @triton.jit
    def _nearest_e8_8(x0, x1, x2, x3, x4, x5, x6, x7):
        """Exact Conway-Sloane O(8) nearest point in E8 = D8 U (D8 + 1/2 * 1)."""
        a0, a1, a2, a3, a4, a5, a6, a7 = _nearest_d8_8(x0, x1, x2, x3, x4, x5, x6, x7)
        b0, b1, b2, b3, b4, b5, b6, b7 = _nearest_d8_8(
            x0 - 0.5, x1 - 0.5, x2 - 0.5, x3 - 0.5,
            x4 - 0.5, x5 - 0.5, x6 - 0.5, x7 - 0.5,
        )
        b0 = b0 + 0.5
        b1 = b1 + 0.5
        b2 = b2 + 0.5
        b3 = b3 + 0.5
        b4 = b4 + 0.5
        b5 = b5 + 0.5
        b6 = b6 + 0.5
        b7 = b7 + 0.5

        da = (
            (x0 - a0) * (x0 - a0) + (x1 - a1) * (x1 - a1)
            + (x2 - a2) * (x2 - a2) + (x3 - a3) * (x3 - a3)
            + (x4 - a4) * (x4 - a4) + (x5 - a5) * (x5 - a5)
            + (x6 - a6) * (x6 - a6) + (x7 - a7) * (x7 - a7)
        )
        db = (
            (x0 - b0) * (x0 - b0) + (x1 - b1) * (x1 - b1)
            + (x2 - b2) * (x2 - b2) + (x3 - b3) * (x3 - b3)
            + (x4 - b4) * (x4 - b4) + (x5 - b5) * (x5 - b5)
            + (x6 - b6) * (x6 - b6) + (x7 - b7) * (x7 - b7)
        )
        pick_a = da <= db
        return (
            tl.where(pick_a, a0, b0),
            tl.where(pick_a, a1, b1),
            tl.where(pick_a, a2, b2),
            tl.where(pick_a, a3, b3),
            tl.where(pick_a, a4, b4),
            tl.where(pick_a, a5, b5),
            tl.where(pick_a, a6, b6),
            tl.where(pick_a, a7, b7),
        )

    @triton.jit
    def _decode_e8_voronoi_8(z0, z1, z2, z3, z4, z5, z6, z7, m: tl.constexpr, inv_m: tl.constexpr):
        """Sparse E8 Voronoi coset decode: q = (z @ B + a) - m * nearest_e8((z @ B + a)/m - EPS)."""
        h = 0.5 * z7
        w0 = 2.0 * z0 - z1 + h + 0.5
        w1 = z1 - z2 + h
        w2 = z2 - z3 + h
        w3 = z3 - z4 + h
        w4 = z4 - z5 + h
        w5 = z5 - z6 + h
        w6 = z6 + h
        w7 = h

        r0, r1, r2, r3, r4, r5, r6, r7 = _nearest_e8_8(
            w0 * inv_m - 1.0e-3,
            w1 * inv_m - 1.7e-3,
            w2 * inv_m - 2.3e-3,
            w3 * inv_m - 3.1e-3,
            w4 * inv_m - 3.7e-3,
            w5 * inv_m - 4.1e-3,
            w6 * inv_m - 4.7e-3,
            w7 * inv_m - 5.3e-3,
        )
        return (
            w0 - m * r0,
            w1 - m * r1,
            w2 - m * r2,
            w3 - m * r3,
            w4 - m * r4,
            w5 - m * r5,
            w6 - m * r6,
            w7 - m * r7,
        )

    @triton.jit
    def _unpack_8(packed_ptr, row_offset, k8_offs, mask_k8, BITS: tl.constexpr):
        """Load and unpack 8 b-bit integer coordinates into float32 registers."""
        if BITS == 2:
            raw = tl.load(packed_ptr + row_offset + k8_offs, mask=mask_k8, other=0).to(tl.uint32)
            z0 = (raw & 0x3).to(tl.float32)
            z1 = ((raw >> 2) & 0x3).to(tl.float32)
            z2 = ((raw >> 4) & 0x3).to(tl.float32)
            z3 = ((raw >> 6) & 0x3).to(tl.float32)
            z4 = ((raw >> 8) & 0x3).to(tl.float32)
            z5 = ((raw >> 10) & 0x3).to(tl.float32)
            z6 = ((raw >> 12) & 0x3).to(tl.float32)
            z7 = ((raw >> 14) & 0x3).to(tl.float32)
            return z0, z1, z2, z3, z4, z5, z6, z7
        elif BITS == 3:
            base = (row_offset + k8_offs) * 3
            b0 = tl.load(packed_ptr + base + 0, mask=mask_k8, other=0).to(tl.uint32)
            b1 = tl.load(packed_ptr + base + 1, mask=mask_k8, other=0).to(tl.uint32)
            b2 = tl.load(packed_ptr + base + 2, mask=mask_k8, other=0).to(tl.uint32)
            raw = b0 | (b1 << 8) | (b2 << 16)
            z0 = (raw & 0x7).to(tl.float32)
            z1 = ((raw >> 3) & 0x7).to(tl.float32)
            z2 = ((raw >> 6) & 0x7).to(tl.float32)
            z3 = ((raw >> 9) & 0x7).to(tl.float32)
            z4 = ((raw >> 12) & 0x7).to(tl.float32)
            z5 = ((raw >> 15) & 0x7).to(tl.float32)
            z6 = ((raw >> 18) & 0x7).to(tl.float32)
            z7 = ((raw >> 21) & 0x7).to(tl.float32)
            return z0, z1, z2, z3, z4, z5, z6, z7
        else:
            raw = tl.load(packed_ptr + row_offset + k8_offs, mask=mask_k8, other=0).to(tl.uint32)
            z0 = (raw & 0xF).to(tl.float32)
            z1 = ((raw >> 4) & 0xF).to(tl.float32)
            z2 = ((raw >> 8) & 0xF).to(tl.float32)
            z3 = ((raw >> 12) & 0xF).to(tl.float32)
            z4 = ((raw >> 16) & 0xF).to(tl.float32)
            z5 = ((raw >> 20) & 0xF).to(tl.float32)
            z6 = ((raw >> 24) & 0xF).to(tl.float32)
            z7 = ((raw >> 28) & 0xF).to(tl.float32)
            return z0, z1, z2, z3, z4, z5, z6, z7

    @triton.jit
    def _e8_gemv_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K8,
        n_groups,
        HAS_BIAS: tl.constexpr,
        BITS: tl.constexpr,
        M_VAL: tl.constexpr,
        INV_M: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_K8: tl.constexpr,
    ):
        """Fused bit-packed E8 Voronoi decode + GEMV: computes (M, K) @ (N, K)^T per row."""
        row = tl.program_id(0)
        batch = tl.program_id(1)
        if row >= N or batch >= M:
            return

        w_row_off = row * K8
        s_row_off = row * n_groups
        x_row_off = batch * (K8 * 8)

        acc = tl.zeros((BLOCK_K8,), dtype=tl.float32)
        for k8_start in range(0, K8, BLOCK_K8):
            k8_offs = k8_start + tl.arange(0, BLOCK_K8)
            mask = k8_offs < K8
            z0, z1, z2, z3, z4, z5, z6, z7 = _unpack_8(packed_ptr, w_row_off, k8_offs, mask, BITS)
            q0, q1, q2, q3, q4, q5, q6, q7 = _decode_e8_voronoi_8(
                z0, z1, z2, z3, z4, z5, z6, z7, M_VAL, INV_M
            )
            g_offs = k8_offs // GROUP_K8
            sc = tl.load(scales_ptr + s_row_off + g_offs, mask=mask, other=0.0).to(tl.float32)

            x_base = x_row_off + k8_offs * 8
            x0 = tl.load(x_ptr + x_base + 0, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_base + 1, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 2, mask=mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 3, mask=mask, other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_base + 4, mask=mask, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_base + 5, mask=mask, other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_base + 6, mask=mask, other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_base + 7, mask=mask, other=0.0).to(tl.float32)

            dot = (
                x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
                + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7
            )
            acc += dot * sc

        total = tl.sum(acc, axis=0)
        if HAS_BIAS:
            total += tl.load(bias_ptr + row).to(tl.float32)
        tl.store(out_ptr + batch * N + row, total)

    @triton.jit
    def _e8_dequant_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        N,
        K8,
        n_groups,
        BITS: tl.constexpr,
        M_VAL: tl.constexpr,
        INV_M: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_K8: tl.constexpr,
    ):
        """Materialize rotated weight matrix W_rot (N, K) from packed E8 Voronoi codes."""
        row = tl.program_id(0)
        k8_tile = tl.program_id(1)
        if row >= N:
            return

        k8_offs = k8_tile * BLOCK_K8 + tl.arange(0, BLOCK_K8)
        mask = k8_offs < K8
        w_row_off = row * K8
        s_row_off = row * n_groups

        z0, z1, z2, z3, z4, z5, z6, z7 = _unpack_8(packed_ptr, w_row_off, k8_offs, mask, BITS)
        q0, q1, q2, q3, q4, q5, q6, q7 = _decode_e8_voronoi_8(
            z0, z1, z2, z3, z4, z5, z6, z7, M_VAL, INV_M
        )
        g_offs = k8_offs // GROUP_K8
        sc = tl.load(scales_ptr + s_row_off + g_offs, mask=mask, other=0.0).to(tl.float32)

        out_base = row * (K8 * 8) + k8_offs * 8
        tl.store(out_ptr + out_base + 0, q0 * sc, mask=mask)
        tl.store(out_ptr + out_base + 1, q1 * sc, mask=mask)
        tl.store(out_ptr + out_base + 2, q2 * sc, mask=mask)
        tl.store(out_ptr + out_base + 3, q3 * sc, mask=mask)
        tl.store(out_ptr + out_base + 4, q4 * sc, mask=mask)
        tl.store(out_ptr + out_base + 5, q5 * sc, mask=mask)
        tl.store(out_ptr + out_base + 6, q6 * sc, mask=mask)
        tl.store(out_ptr + out_base + 7, q7 * sc, mask=mask)


def e8_voronoi_gemv_triton(
    x_rot: torch.Tensor,
    packed_weight: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton E8 Voronoi decode + GEMV for small-batch decode on CUDA."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    orig_shape = x_rot.shape
    k = orig_shape[-1]
    n = scales.shape[0]
    k8 = k // 8
    n_groups = scales.shape[1]
    x_2d = x_rot.contiguous().reshape(-1, k)
    m = x_2d.shape[0]
    out = torch.empty((m, n), device=x_rot.device, dtype=x_rot.dtype)

    m_val = float(1 << bits)
    inv_m = 1.0 / m_val
    group_k8 = group_size // 8
    block_k8 = 64 if k8 >= 64 else max(16, triton.next_power_of_2(k8))
    has_bias = bias is not None
    bias_arg = bias if has_bias else out

    _e8_gemv_kernel[(n, m)](
        x_2d,
        packed_weight,
        scales,
        bias_arg,
        out,
        m,
        n,
        k8,
        n_groups,
        HAS_BIAS=has_bias,
        BITS=bits,
        M_VAL=m_val,
        INV_M=inv_m,
        GROUP_K8=group_k8,
        BLOCK_K8=block_k8,
        num_warps=4,
    )
    return out.reshape(*orig_shape[:-1], n)


def e8_voronoi_dequant_triton(
    packed_weight: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize packed E8 Voronoi weight matrix to (N, K) on CUDA via Triton."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    n = scales.shape[0]
    n_groups = scales.shape[1]
    k = n_groups * group_size
    k8 = k // 8
    out = torch.empty((n, k), device=packed_weight.device, dtype=out_dtype)

    m_val = float(1 << bits)
    inv_m = 1.0 / m_val
    group_k8 = group_size // 8
    block_k8 = 64 if k8 >= 64 else max(16, triton.next_power_of_2(k8))
    grid = (n, triton.cdiv(k8, block_k8))

    _e8_dequant_kernel[grid](
        packed_weight,
        scales,
        out,
        n,
        k8,
        n_groups,
        BITS=bits,
        M_VAL=m_val,
        INV_M=inv_m,
        GROUP_K8=group_k8,
        BLOCK_K8=block_k8,
        num_warps=4,
    )
    return out
