"""Fused Triton v2 kernels for zero-LUT bit-packed Conway-Sloane E8 Voronoi quantization.

Key v2 optimizations over v1 (targeting T4/A100/H100 memory-bandwidth saturation):
  1. Coalesced transposed layout (0 extra bytes):
       - 2-bit: uint16 (K8, N) contiguous along N
       - 3-bit: int32  (K8 // 4, 3, N) packing 32 weights (96 bits) into 3 contiguous 32-bit words
       - 4-bit: int32  (K8, N) contiguous along N
       - scales: float16 (n_groups, N) loaded once per group across BLOCK_N threads
  2. Multi-row (BLOCK_N=64) threadblocks: 1 thread = 1 output row, sharing a single uniform
     scalar load of x across 64 threads with zero intra-block reduction.
  3. Dynamic Split-K with deterministic FP32 partial-sum reduction for small-N layers (e.g. Qwen k/v_proj).
  4. Fast branchless 7-FMAX _nearest_d8_8 decoder (>60% fewer ALU instructions than v1 tournament).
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
        """Fast branchless Conway-Sloane O(8) D8 decoder using 7 FMAX ops."""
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
        odd = (s - 2.0 * tl.floor(s * 0.5)) > 0.5

        # Strictly distinct tiny offsets break ties cleanly without affecting E8_TIE_EPS comparisons
        a0 = tl.abs(d0)
        a1 = tl.abs(d1) + 1.0e-6
        a2 = tl.abs(d2) + 2.0e-6
        a3 = tl.abs(d3) + 3.0e-6
        a4 = tl.abs(d4) + 4.0e-6
        a5 = tl.abs(d5) + 5.0e-6
        a6 = tl.abs(d6) + 6.0e-6
        a7 = tl.abs(d7) + 7.0e-6

        m01 = tl.maximum(a0, a1)
        m23 = tl.maximum(a2, a3)
        m45 = tl.maximum(a4, a5)
        m67 = tl.maximum(a6, a7)
        max_a = tl.maximum(tl.maximum(m01, m23), tl.maximum(m45, m67))

        r0 = tl.where(odd & (a0 == max_a), r0 + tl.where(d0 >= 0.0, 1.0, -1.0), r0)
        r1 = tl.where(odd & (a1 == max_a), r1 + tl.where(d1 >= 0.0, 1.0, -1.0), r1)
        r2 = tl.where(odd & (a2 == max_a), r2 + tl.where(d2 >= 0.0, 1.0, -1.0), r2)
        r3 = tl.where(odd & (a3 == max_a), r3 + tl.where(d3 >= 0.0, 1.0, -1.0), r3)
        r4 = tl.where(odd & (a4 == max_a), r4 + tl.where(d4 >= 0.0, 1.0, -1.0), r4)
        r5 = tl.where(odd & (a5 == max_a), r5 + tl.where(d5 >= 0.0, 1.0, -1.0), r5)
        r6 = tl.where(odd & (a6 == max_a), r6 + tl.where(d6 >= 0.0, 1.0, -1.0), r6)
        r7 = tl.where(odd & (a7 == max_a), r7 + tl.where(d7 >= 0.0, 1.0, -1.0), r7)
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
    def _decode_dot_u24(
        u, x_ptr, x_base, m_val: tl.constexpr, inv_m: tl.constexpr
    ):
        """Unpack 8 x 3-bit lanes from low 24 bits of uint32 u, decode E8, and dot with x."""
        z0 = (u & 0x7).to(tl.float32)
        z1 = ((u >> 3) & 0x7).to(tl.float32)
        z2 = ((u >> 6) & 0x7).to(tl.float32)
        z3 = ((u >> 9) & 0x7).to(tl.float32)
        z4 = ((u >> 12) & 0x7).to(tl.float32)
        z5 = ((u >> 15) & 0x7).to(tl.float32)
        z6 = ((u >> 18) & 0x7).to(tl.float32)
        z7 = ((u >> 21) & 0x7).to(tl.float32)
        q0, q1, q2, q3, q4, q5, q6, q7 = _decode_e8_voronoi_8(
            z0, z1, z2, z3, z4, z5, z6, z7, m_val, inv_m
        )
        x0 = tl.load(x_ptr + x_base + 0).to(tl.float32)
        x1 = tl.load(x_ptr + x_base + 1).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + 2).to(tl.float32)
        x3 = tl.load(x_ptr + x_base + 3).to(tl.float32)
        x4 = tl.load(x_ptr + x_base + 4).to(tl.float32)
        x5 = tl.load(x_ptr + x_base + 5).to(tl.float32)
        x6 = tl.load(x_ptr + x_base + 6).to(tl.float32)
        x7 = tl.load(x_ptr + x_base + 7).to(tl.float32)
        return (
            x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
            + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7
        )

    @triton.jit
    def _e8_gemv_v2_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        N,
        K,
        n_groups,
        g_per_split,
        HAS_BIAS: tl.constexpr,
        BITS: tl.constexpr,
        M_VAL: tl.constexpr,
        INV_M: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Coalesced multi-row Split-K GEMV for 2-bit (uint16) and 4-bit (int32) E8 weights.

        packed_ptr layout: (K8, N) contiguous along N.
        scales_ptr layout: (n_groups, N) contiguous along N.
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g_start = pid_k * g_per_split
        g_end = tl.minimum(g_start + g_per_split, n_groups)

        x_row = pid_m * K
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for g in range(g_start, g_end):
            sc = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
            g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            k8_base = g * GROUP_K8
            for local_k8 in tl.static_range(0, GROUP_K8):
                k8 = k8_base + local_k8
                raw = tl.load(packed_ptr + k8 * N + n_offs, mask=mask_n, other=0).to(tl.uint32)
                if BITS == 2:
                    z0 = (raw & 0x3).to(tl.float32)
                    z1 = ((raw >> 2) & 0x3).to(tl.float32)
                    z2 = ((raw >> 4) & 0x3).to(tl.float32)
                    z3 = ((raw >> 6) & 0x3).to(tl.float32)
                    z4 = ((raw >> 8) & 0x3).to(tl.float32)
                    z5 = ((raw >> 10) & 0x3).to(tl.float32)
                    z6 = ((raw >> 12) & 0x3).to(tl.float32)
                    z7 = ((raw >> 14) & 0x3).to(tl.float32)
                else:
                    z0 = (raw & 0xF).to(tl.float32)
                    z1 = ((raw >> 4) & 0xF).to(tl.float32)
                    z2 = ((raw >> 8) & 0xF).to(tl.float32)
                    z3 = ((raw >> 12) & 0xF).to(tl.float32)
                    z4 = ((raw >> 16) & 0xF).to(tl.float32)
                    z5 = ((raw >> 20) & 0xF).to(tl.float32)
                    z6 = ((raw >> 24) & 0xF).to(tl.float32)
                    z7 = ((raw >> 28) & 0xF).to(tl.float32)

                q0, q1, q2, q3, q4, q5, q6, q7 = _decode_e8_voronoi_8(
                    z0, z1, z2, z3, z4, z5, z6, z7, M_VAL, INV_M
                )
                x_base = x_row + k8 * 8
                x0 = tl.load(x_ptr + x_base + 0).to(tl.float32)
                x1 = tl.load(x_ptr + x_base + 1).to(tl.float32)
                x2 = tl.load(x_ptr + x_base + 2).to(tl.float32)
                x3 = tl.load(x_ptr + x_base + 3).to(tl.float32)
                x4 = tl.load(x_ptr + x_base + 4).to(tl.float32)
                x5 = tl.load(x_ptr + x_base + 5).to(tl.float32)
                x6 = tl.load(x_ptr + x_base + 6).to(tl.float32)
                x7 = tl.load(x_ptr + x_base + 7).to(tl.float32)
                g_acc += (
                    x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
                    + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7
                )
            acc += g_acc * sc

        if SPLIT_K == 1:
            if HAS_BIAS:
                acc += tl.load(bias_ptr + n_offs, mask=mask_n, other=0.0).to(tl.float32)
            tl.store(out_ptr + pid_m * N + n_offs, acc, mask=mask_n)
        else:
            out_off = (pid_k * tl.num_programs(2) + pid_m) * N + n_offs
            tl.store(out_ptr + out_off, acc, mask=mask_n)

    @triton.jit
    def _e8_gemv_v2_3bit_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        bias_ptr,
        out_ptr,
        N,
        K,
        n_groups,
        g_per_split,
        HAS_BIAS: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """Coalesced multi-row Split-K GEMV for 3-bit E8 weights packed as int32 (K8//4, 3, N)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g_start = pid_k * g_per_split
        g_end = tl.minimum(g_start + g_per_split, n_groups)

        x_row = pid_m * K
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        GROUP_Q: tl.constexpr = GROUP_K8 // 4

        for g in range(g_start, g_end):
            sc = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
            g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            q_base = g * GROUP_Q
            for local_q in tl.static_range(0, GROUP_Q):
                qi = q_base + local_q
                word_base = qi * (3 * N) + n_offs
                # Always cast to uint32 before right-shift so shift is logical, not arithmetic
                w0 = tl.load(packed_ptr + word_base + 0 * N, mask=mask_n, other=0).to(tl.uint32)
                w1 = tl.load(packed_ptr + word_base + 1 * N, mask=mask_n, other=0).to(tl.uint32)
                w2 = tl.load(packed_ptr + word_base + 2 * N, mask=mask_n, other=0).to(tl.uint32)

                u0 = w0 & 0xFFFFFF
                u1 = (w0 >> 24) | ((w1 & 0xFFFF) << 8)
                u2 = (w1 >> 16) | ((w2 & 0xFF) << 16)
                u3 = (w2 >> 8) & 0xFFFFFF

                x_base = x_row + qi * 32
                g_acc += _decode_dot_u24(u0, x_ptr, x_base + 0, 8.0, 0.125)
                g_acc += _decode_dot_u24(u1, x_ptr, x_base + 8, 8.0, 0.125)
                g_acc += _decode_dot_u24(u2, x_ptr, x_base + 16, 8.0, 0.125)
                g_acc += _decode_dot_u24(u3, x_ptr, x_base + 24, 8.0, 0.125)
            acc += g_acc * sc

        if SPLIT_K == 1:
            if HAS_BIAS:
                acc += tl.load(bias_ptr + n_offs, mask=mask_n, other=0.0).to(tl.float32)
            tl.store(out_ptr + pid_m * N + n_offs, acc, mask=mask_n)
        else:
            out_off = (pid_k * tl.num_programs(2) + pid_m) * N + n_offs
            tl.store(out_ptr + out_off, acc, mask=mask_n)

    @triton.jit
    def _e8_dequant_v2_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        N,
        K,
        BITS: tl.constexpr,
        M_VAL: tl.constexpr,
        INV_M: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Materialize rotated weight matrix W_rot (N, K) from coalesced 2-bit / 4-bit layout."""
        pid_n = tl.program_id(0)
        k8 = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g = k8 // GROUP_K8
        sc = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
        raw = tl.load(packed_ptr + k8 * N + n_offs, mask=mask_n, other=0).to(tl.uint32)
        if BITS == 2:
            z0 = (raw & 0x3).to(tl.float32)
            z1 = ((raw >> 2) & 0x3).to(tl.float32)
            z2 = ((raw >> 4) & 0x3).to(tl.float32)
            z3 = ((raw >> 6) & 0x3).to(tl.float32)
            z4 = ((raw >> 8) & 0x3).to(tl.float32)
            z5 = ((raw >> 10) & 0x3).to(tl.float32)
            z6 = ((raw >> 12) & 0x3).to(tl.float32)
            z7 = ((raw >> 14) & 0x3).to(tl.float32)
        else:
            z0 = (raw & 0xF).to(tl.float32)
            z1 = ((raw >> 4) & 0xF).to(tl.float32)
            z2 = ((raw >> 8) & 0xF).to(tl.float32)
            z3 = ((raw >> 12) & 0xF).to(tl.float32)
            z4 = ((raw >> 16) & 0xF).to(tl.float32)
            z5 = ((raw >> 20) & 0xF).to(tl.float32)
            z6 = ((raw >> 24) & 0xF).to(tl.float32)
            z7 = ((raw >> 28) & 0xF).to(tl.float32)

        q0, q1, q2, q3, q4, q5, q6, q7 = _decode_e8_voronoi_8(
            z0, z1, z2, z3, z4, z5, z6, z7, M_VAL, INV_M
        )
        out_base = n_offs * K + k8 * 8
        tl.store(out_ptr + out_base + 0, q0 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 1, q1 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 2, q2 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 3, q3 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 4, q4 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 5, q5 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 6, q6 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 7, q7 * sc, mask=mask_n)

    @triton.jit
    def _store_u24(u, sc, out_ptr, out_base, mask_n):
        z0 = (u & 0x7).to(tl.float32)
        z1 = ((u >> 3) & 0x7).to(tl.float32)
        z2 = ((u >> 6) & 0x7).to(tl.float32)
        z3 = ((u >> 9) & 0x7).to(tl.float32)
        z4 = ((u >> 12) & 0x7).to(tl.float32)
        z5 = ((u >> 15) & 0x7).to(tl.float32)
        z6 = ((u >> 18) & 0x7).to(tl.float32)
        z7 = ((u >> 21) & 0x7).to(tl.float32)
        q0, q1, q2, q3, q4, q5, q6, q7 = _decode_e8_voronoi_8(
            z0, z1, z2, z3, z4, z5, z6, z7, 8.0, 0.125
        )
        tl.store(out_ptr + out_base + 0, q0 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 1, q1 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 2, q2 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 3, q3 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 4, q4 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 5, q5 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 6, q6 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 7, q7 * sc, mask=mask_n)

    @triton.jit
    def _e8_dequant_v2_3bit_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        N,
        K,
        GROUP_Q: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Materialize rotated weight matrix W_rot (N, K) from coalesced 3-bit (K8//4, 3, N) layout."""
        pid_n = tl.program_id(0)
        qi = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g = qi // GROUP_Q
        sc = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
        word_base = qi * (3 * N) + n_offs
        w0 = tl.load(packed_ptr + word_base + 0 * N, mask=mask_n, other=0).to(tl.uint32)
        w1 = tl.load(packed_ptr + word_base + 1 * N, mask=mask_n, other=0).to(tl.uint32)
        w2 = tl.load(packed_ptr + word_base + 2 * N, mask=mask_n, other=0).to(tl.uint32)

        u0 = w0 & 0xFFFFFF
        u1 = (w0 >> 24) | ((w1 & 0xFFFF) << 8)
        u2 = (w1 >> 16) | ((w2 & 0xFF) << 16)
        u3 = (w2 >> 8) & 0xFFFFFF

        out_base = n_offs * K + qi * 32
        _store_u24(u0, sc, out_ptr, out_base + 0, mask_n)
        _store_u24(u1, sc, out_ptr, out_base + 8, mask_n)
        _store_u24(u2, sc, out_ptr, out_base + 16, mask_n)
        _store_u24(u3, sc, out_ptr, out_base + 24, mask_n)


def e8_voronoi_gemv_triton(
    x_rot: torch.Tensor,
    packed_weight_t: torch.Tensor,
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Coalesced multi-row Split-K Triton E8 Voronoi GEMV for small-batch CUDA decode."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    orig_shape = x_rot.shape
    k = orig_shape[-1]
    n_groups = scales_t.shape[0]
    n = scales_t.shape[1]
    x_2d = x_rot.contiguous().reshape(-1, k)
    m = x_2d.shape[0]

    block_n = 64
    num_warps = 2 if n <= 2048 else 4
    if n <= 512:
        split_k = 8
    elif n <= 2048:
        split_k = 4
    elif n <= 4096:
        split_k = 2
    else:
        split_k = 1
    split_k = max(1, min(split_k, n_groups))
    g_per_split = (n_groups + split_k - 1) // split_k

    group_k8 = group_size // 8
    has_bias = bias is not None and split_k == 1
    grid = (triton.cdiv(n, block_n), split_k, m)

    if split_k == 1:
        out = torch.empty((m, n), device=x_rot.device, dtype=x_rot.dtype)
        bias_arg = bias if has_bias else out
        target = out
    else:
        partial = torch.empty((split_k, m, n), device=x_rot.device, dtype=torch.float32)
        bias_arg = partial
        target = partial

    if bits == 3:
        _e8_gemv_v2_3bit_kernel[grid](
            x_2d,
            packed_weight_t,
            scales_t,
            bias_arg,
            target,
            n,
            k,
            n_groups,
            g_per_split,
            HAS_BIAS=has_bias,
            GROUP_K8=group_k8,
            BLOCK_N=block_n,
            SPLIT_K=split_k,
            num_warps=num_warps,
        )
    else:
        m_val = float(1 << bits)
        inv_m = 1.0 / m_val
        _e8_gemv_v2_kernel[grid](
            x_2d,
            packed_weight_t,
            scales_t,
            bias_arg,
            target,
            n,
            k,
            n_groups,
            g_per_split,
            HAS_BIAS=has_bias,
            BITS=bits,
            M_VAL=m_val,
            INV_M=inv_m,
            GROUP_K8=group_k8,
            BLOCK_N=block_n,
            SPLIT_K=split_k,
            num_warps=num_warps,
        )

    if split_k == 1:
        return out.reshape(*orig_shape[:-1], n)
    res = partial.sum(dim=0)
    if bias is not None:
        res = res + bias.float()
    return res.to(x_rot.dtype).reshape(*orig_shape[:-1], n)


def e8_voronoi_dequant_triton(
    packed_weight_t: torch.Tensor,
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize coalesced packed E8 Voronoi weights to (N, K) on CUDA via Triton."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    n_groups = scales_t.shape[0]
    n = scales_t.shape[1]
    k = n_groups * group_size
    k8 = k // 8
    block_n = 64
    out = torch.empty((n, k), device=packed_weight_t.device, dtype=out_dtype)

    if bits == 3:
        _e8_dequant_v2_3bit_kernel[(triton.cdiv(n, block_n), k8 // 4)](
            packed_weight_t,
            scales_t,
            out,
            n,
            k,
            GROUP_Q=(group_size // 8) // 4,
            BLOCK_N=block_n,
            num_warps=4,
        )
    else:
        m_val = float(1 << bits)
        inv_m = 1.0 / m_val
        _e8_dequant_v2_kernel[(triton.cdiv(n, block_n), k8)](
            packed_weight_t,
            scales_t,
            out,
            n,
            k,
            BITS=bits,
            M_VAL=m_val,
            INV_M=inv_m,
            GROUP_K8=group_size // 8,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return out
