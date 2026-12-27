"""Ultra-fast L1-resident 2 KiB E8P & Residual-E8 Triton CUDA kernels.

Eliminates the Tesla T4 FP32 ALU bottleneck measured on online Voronoi decoding:
  - 2-bit: 1x L1 load from 2 KiB E8P table + tree-XOR parity + hoisted-0.5 sign-mag FMAs
  - 3-bit: 1x E8P table load (2 KiB) + 1x E8 root table load (1 KiB)
  - 4-bit: 2x E8P table loads from the exact same 2 KiB table

Includes TWO specialized decode paths:
  1. `_e8p_gemv_kernel` (M = 1): single-request decode with low register count and
     Split-K parallelism across K groups.
  2. `_e8p_batched_gemm_kernel` (2 <= M <= 64): fused tiled decode-GEMM that loads
     and decodes each 8D packed weight block ONCE per (BLOCK_N, k8) tile and reuses
     it across BLOCK_M activation rows simultaneously — cutting HBM weight traffic
     and LUT decode ALU by up to 16x vs per-row GEMV and avoiding FP16 weight
     materialization in HBM for serving batch sizes M = 2..64.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .e8_triton import HAS_TRITON, triton_available
from .e8p_codec import E8P_ALPHA3, E8P_ALPHA4, _get_key_to_idx, get_e8_root_tables, get_e8p_tables

_SM_COUNT_CACHE: Dict[int, int] = {}


def _device_sm_count(device: torch.device) -> int:
    idx = int(device.index or 0)
    cached = _SM_COUNT_CACHE.get(idx)
    if cached is not None:
        return cached
    sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    _SM_COUNT_CACHE[idx] = sm
    return sm

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _e8p_unpack_2x(code_u32, lut_ptr):
        """Decode 16-bit E8P codeword to 2*q in {+-1, +-3, +-5, +-7}^8 via 2 KiB L1 LUT.

        Folding the 0.5 factor into `scale * 0.5` once per group saves 8 FADD + 8 FMUL
        instructions per 8D block, and tree-XOR cuts parity from 7 serial stages to 3.
        """
        idx = code_u32 & 0x1FF
        sgn = (code_u32 >> 9) & 0x7F
        entry = tl.load(lut_ptr + idx).to(tl.uint32)

        # Tree-XOR 8th sign parity: sum(2*q) == 0 (mod 4)
        p = sgn ^ (sgn >> 4)
        p = p ^ (p >> 2)
        p7 = (p ^ (p >> 1) ^ (entry >> 16)) & 1

        m0 = (((entry & 3) << 1) | 1).to(tl.float32)
        m1 = ((((entry >> 2) & 3) << 1) | 1).to(tl.float32)
        m2 = ((((entry >> 4) & 3) << 1) | 1).to(tl.float32)
        m3 = ((((entry >> 6) & 3) << 1) | 1).to(tl.float32)
        m4 = ((((entry >> 8) & 3) << 1) | 1).to(tl.float32)
        m5 = ((((entry >> 10) & 3) << 1) | 1).to(tl.float32)
        m6 = ((((entry >> 12) & 3) << 1) | 1).to(tl.float32)
        m7 = ((((entry >> 14) & 3) << 1) | 1).to(tl.float32)

        q0 = tl.where((sgn & 1) != 0, -m0, m0)
        q1 = tl.where(((sgn >> 1) & 1) != 0, -m1, m1)
        q2 = tl.where(((sgn >> 2) & 1) != 0, -m2, m2)
        q3 = tl.where(((sgn >> 3) & 1) != 0, -m3, m3)
        q4 = tl.where(((sgn >> 4) & 1) != 0, -m4, m4)
        q5 = tl.where(((sgn >> 5) & 1) != 0, -m5, m5)
        q6 = tl.where(((sgn >> 6) & 1) != 0, -m6, m6)
        q7 = tl.where(p7 != 0, -m7, m7)
        return q0, q1, q2, q3, q4, q5, q6, q7

    @triton.jit
    def _e8root_unpack_2x(code_u32, root_lut_ptr, alpha3: tl.constexpr):
        """Decode 8-bit E8 root residual scaled by 2 * (0.5 * alpha3) = alpha3."""
        re = tl.load(root_lut_ptr + (code_u32 & 0xFF)).to(tl.uint32)
        r0 = (((re) & 7).to(tl.float32) - 2.0) * alpha3
        r1 = (((re >> 3) & 7).to(tl.float32) - 2.0) * alpha3
        r2 = (((re >> 6) & 7).to(tl.float32) - 2.0) * alpha3
        r3 = (((re >> 9) & 7).to(tl.float32) - 2.0) * alpha3
        r4 = (((re >> 12) & 7).to(tl.float32) - 2.0) * alpha3
        r5 = (((re >> 15) & 7).to(tl.float32) - 2.0) * alpha3
        r6 = (((re >> 18) & 7).to(tl.float32) - 2.0) * alpha3
        r7 = (((re >> 21) & 7).to(tl.float32) - 2.0) * alpha3
        return r0, r1, r2, r3, r4, r5, r6, r7

    @triton.jit
    def _e8p_decode_block_2x(
        raw,
        aux_ptr,
        k8_n_off,
        mask_n,
        lut_ptr,
        root_lut_ptr,
        BITS: tl.constexpr,
        ALPHA3: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Decode one 8D E8P block (2-, 3-, or 4-bit) into 2*q0..2*q7."""
        if BITS == 2:
            return _e8p_unpack_2x(raw, lut_ptr)
        elif BITS == 3:
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_2x(raw, lut_ptr)
            c2 = tl.load(aux_ptr + k8_n_off, mask=mask_n, other=0).to(tl.uint32)
            r0, r1, r2, r3, r4, r5, r6, r7 = _e8root_unpack_2x(c2, root_lut_ptr, ALPHA3)
            return q0 + r0, q1 + r1, q2 + r2, q3 + r3, q4 + r4, q5 + r5, q6 + r6, q7 + r7
        else:
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_2x(raw & 0xFFFF, lut_ptr)
            r0, r1, r2, r3, r4, r5, r6, r7 = _e8p_unpack_2x((raw >> 16) & 0xFFFF, lut_ptr)
            return (
                q0 + ALPHA4 * r0,
                q1 + ALPHA4 * r1,
                q2 + ALPHA4 * r2,
                q3 + ALPHA4 * r3,
                q4 + ALPHA4 * r4,
                q5 + ALPHA4 * r5,
                q6 + ALPHA4 * r6,
                q7 + ALPHA4 * r7,
            )

    @triton.jit
    def _e8p_gemv_kernel(
        x_ptr,
        primary_ptr,
        aux_ptr,
        scales_ptr,
        bias_ptr,
        lut_ptr,
        root_lut_ptr,
        out_ptr,
        N,
        K,
        n_groups,
        g_per_split,
        HAS_BIAS: tl.constexpr,
        BITS: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        ALPHA3: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Coalesced Split-K L1-LUT E8P GEMV kernel for M=1 decode."""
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
            sc_half = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32) * 0.5
            g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            k8_base = g * GROUP_K8
            for local_k8 in range(0, GROUP_K8):
                k8 = k8_base + local_k8
                x_base = x_row + k8 * 8
                x0 = tl.load(x_ptr + x_base + 0).to(tl.float32)
                x1 = tl.load(x_ptr + x_base + 1).to(tl.float32)
                x2 = tl.load(x_ptr + x_base + 2).to(tl.float32)
                x3 = tl.load(x_ptr + x_base + 3).to(tl.float32)
                x4 = tl.load(x_ptr + x_base + 4).to(tl.float32)
                x5 = tl.load(x_ptr + x_base + 5).to(tl.float32)
                x6 = tl.load(x_ptr + x_base + 6).to(tl.float32)
                x7 = tl.load(x_ptr + x_base + 7).to(tl.float32)

                k8_n_off = k8 * N + n_offs
                raw = tl.load(primary_ptr + k8_n_off, mask=mask_n, other=0).to(tl.uint32)
                q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_decode_block_2x(
                    raw, aux_ptr, k8_n_off, mask_n, lut_ptr, root_lut_ptr, BITS, ALPHA3, ALPHA4
                )
                g_acc += (
                    x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
                    + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7
                )
            acc += g_acc * sc_half

        if SPLIT_K == 1:
            if HAS_BIAS:
                acc += tl.load(bias_ptr + n_offs, mask=mask_n, other=0.0).to(tl.float32)
            tl.store(out_ptr + pid_m * N + n_offs, acc, mask=mask_n)
        else:
            out_off = (pid_k * tl.num_programs(2) + pid_m) * N + n_offs
            tl.store(out_ptr + out_off, acc, mask=mask_n)

    @triton.jit
    def _e8p_batched_gemm_kernel(
        x_ptr,
        primary_ptr,
        aux_ptr,
        scales_ptr,
        bias_ptr,
        lut_ptr,
        root_lut_ptr,
        out_ptr,
        M,
        N,
        K,
        n_groups,
        g_per_split,
        HAS_BIAS: tl.constexpr,
        BITS: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        ALPHA3: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Fused batched E8P decode-GEMM (M = 2..64): loads & decodes weights ONCE per BLOCK_M tile."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = m_offs < M
        mask_n = n_offs < N

        g_start = pid_k * g_per_split
        g_end = tl.minimum(g_start + g_per_split, n_groups)

        x_rows = m_offs * K
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(g_start, g_end):
            sc_half = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32) * 0.5
            g_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k8_base = g * GROUP_K8
            for local_k8 in range(0, GROUP_K8):
                k8 = k8_base + local_k8
                k8_n_off = k8 * N + n_offs
                # Load and decode each 8D weight block ONCE across all BLOCK_M rows!
                raw = tl.load(primary_ptr + k8_n_off, mask=mask_n, other=0).to(tl.uint32)
                q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_decode_block_2x(
                    raw, aux_ptr, k8_n_off, mask_n, lut_ptr, root_lut_ptr, BITS, ALPHA3, ALPHA4
                )

                x_base = x_rows + k8 * 8
                x0 = tl.load(x_ptr + x_base + 0, mask=mask_m, other=0.0).to(tl.float32)
                x1 = tl.load(x_ptr + x_base + 1, mask=mask_m, other=0.0).to(tl.float32)
                x2 = tl.load(x_ptr + x_base + 2, mask=mask_m, other=0.0).to(tl.float32)
                x3 = tl.load(x_ptr + x_base + 3, mask=mask_m, other=0.0).to(tl.float32)
                x4 = tl.load(x_ptr + x_base + 4, mask=mask_m, other=0.0).to(tl.float32)
                x5 = tl.load(x_ptr + x_base + 5, mask=mask_m, other=0.0).to(tl.float32)
                x6 = tl.load(x_ptr + x_base + 6, mask=mask_m, other=0.0).to(tl.float32)
                x7 = tl.load(x_ptr + x_base + 7, mask=mask_m, other=0.0).to(tl.float32)

                g_acc += x0[:, None] * q0[None, :]
                g_acc += x1[:, None] * q1[None, :]
                g_acc += x2[:, None] * q2[None, :]
                g_acc += x3[:, None] * q3[None, :]
                g_acc += x4[:, None] * q4[None, :]
                g_acc += x5[:, None] * q5[None, :]
                g_acc += x6[:, None] * q6[None, :]
                g_acc += x7[:, None] * q7[None, :]
            acc += g_acc * sc_half[None, :]

        mask_mn = mask_m[:, None] & mask_n[None, :]
        if SPLIT_K == 1:
            if HAS_BIAS:
                b_vec = tl.load(bias_ptr + n_offs, mask=mask_n, other=0.0).to(tl.float32)
                acc += b_vec[None, :]
            tl.store(out_ptr + m_offs[:, None] * N + n_offs[None, :], acc, mask=mask_mn)
        else:
            out_off = (pid_k * M + m_offs[:, None]) * N + n_offs[None, :]
            tl.store(out_ptr + out_off, acc, mask=mask_mn)

    @triton.jit
    def _e8p_dequant_kernel(
        primary_ptr,
        aux_ptr,
        scales_ptr,
        lut_ptr,
        root_lut_ptr,
        out_ptr,
        N,
        K,
        BITS: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ALPHA3: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Materialize rotated weight matrix W_rot (N, K) from coalesced E8P buffers."""
        pid_n = tl.program_id(0)
        k8 = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g = k8 // GROUP_K8
        sc_half = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32) * 0.5
        k8_n_off = k8 * N + n_offs
        raw = tl.load(primary_ptr + k8_n_off, mask=mask_n, other=0).to(tl.uint32)

        q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_decode_block_2x(
            raw, aux_ptr, k8_n_off, mask_n, lut_ptr, root_lut_ptr, BITS, ALPHA3, ALPHA4
        )

        out_base = n_offs * K + k8 * 8
        tl.store(out_ptr + out_base + 0, q0 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 1, q1 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 2, q2 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 3, q3 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 4, q4 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 5, q5 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 6, q6 * sc_half, mask=mask_n)
        tl.store(out_ptr + out_base + 7, q7 * sc_half, mask=mask_n)

    @triton.jit
    def _e8p_dequant_t_kernel(
        primary_ptr,
        aux_ptr,
        scales_ptr,
        lut_ptr,
        root_lut_ptr,
        out_t_ptr,
        N,
        BITS: tl.constexpr,
        GROUP_K8: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ALPHA3: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Materialize transposed W_rot^T (K, N) with 100% coalesced stride-1 reads & writes.

        Avoids the stride-K write amplification of row-major (N, K) dequant and feeds
        directly into cuBLAS FP16 Tensor Cores via `torch.matmul(x_rot, W_rot_T)`.
        """
        pid_n = tl.program_id(0)
        k8 = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g = k8 // GROUP_K8
        sc_half = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32) * 0.5
        k8_n_off = k8 * N + n_offs
        raw = tl.load(primary_ptr + k8_n_off, mask=mask_n, other=0).to(tl.uint32)

        q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_decode_block_2x(
            raw, aux_ptr, k8_n_off, mask_n, lut_ptr, root_lut_ptr, BITS, ALPHA3, ALPHA4
        )

        row_base = (k8 * 8) * N + n_offs
        tl.store(out_t_ptr + row_base + 0 * N, q0 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 1 * N, q1 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 2 * N, q2 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 3 * N, q3 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 4 * N, q4 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 5 * N, q5 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 6 * N, q6 * sc_half, mask=mask_n)
        tl.store(out_t_ptr + row_base + 7 * N, q7 * sc_half, mask=mask_n)

    @triton.jit
    def _e8p_encode_16bit_kernel(
        x_ptr,
        codes_ptr,
        q_ptr,
        k2i_ptr,
        top512_ptr,
        pat_par_ptr,
        lut_n2_ptr,
        N,
        BLOCK_N: tl.constexpr,
    ):
        """Bit-exact O(8) Conway-Sloane + on-GPU 512-pattern fallback E8P 16-bit encoder.

        Eliminates all GPU->CPU sync stalls (`torch.nonzero().numel()`) during offline
        RTN and Block-8 GPTQ packing (~30x faster per encode call on A100/H100).
        """
        pid = tl.program_id(0)
        r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = r < N
        j = tl.arange(0, 8)
        offs = r[:, None] * 8 + j[None, :]
        x = tl.load(x_ptr + offs, mask=rmask[:, None], other=0.0).to(tl.float32)

        y = x - 0.5
        rf = tl.extra.cuda.libdevice.rint(y)
        parity = (tl.sum(rf.to(tl.int32), axis=1) & 1) != 0
        diff = y - rf
        adiff = tl.abs(diff)
        max_val = tl.max(adiff, axis=1)
        best_j = tl.min(tl.where(adiff == max_val[:, None], j[None, :], 99), axis=1)
        rf = tl.where(
            parity[:, None] & (j[None, :] == best_j[:, None]),
            rf + tl.where(diff >= 0.0, 1.0, -1.0),
            rf,
        )

        two_q = 2 * rf.to(tl.int32) + 1
        abs_2q = tl.abs(two_q)
        in_range = tl.sum((abs_2q <= 7).to(tl.int32), axis=1) == 8
        k_lanes = tl.minimum(tl.maximum((abs_2q - 1) >> 1, 0), 3)
        key = tl.sum(k_lanes << (2 * j[None, :]), axis=1)
        idx_fast = tl.where(
            in_range,
            tl.load(k2i_ptr + key, mask=rmask & in_range, other=-1).to(tl.int32),
            -1,
        )

        neg_i = (two_q < 0).to(tl.int32)
        sgn7 = tl.sum(tl.where(j[None, :] < 7, neg_i << j[None, :], 0), axis=1)
        code = idx_fast | (sgn7 << 9)
        q_out = 0.5 * two_q.to(tl.float32)

        is_miss = rmask & (idx_fast < 0)
        if tl.sum(is_miss.to(tl.int32), axis=0) > 0:
            ax = tl.abs(x)
            sn = x < 0.0
            neg_cnt = tl.sum(sn.to(tl.int32), axis=1) & 1
            best_score = tl.full((BLOCK_N,), -1e30, dtype=tl.float32)
            best_idx = tl.zeros((BLOCK_N,), dtype=tl.int32)
            best_nf = tl.zeros((BLOCK_N,), dtype=tl.int32)
            best_mj = tl.zeros((BLOCK_N,), dtype=tl.int32)
            for p_i in range(512):
                p_vec = tl.load(top512_ptr + p_i * 8 + j).to(tl.float32)
                pp = tl.load(pat_par_ptr + p_i).to(tl.int32)
                n2q = 0.25 * tl.load(lut_n2_ptr + p_i).to(tl.float32)
                nf = (neg_cnt + pp) & 1
                prod = ax * p_vec[None, :]
                min_p = tl.min(prod, axis=1)
                mj = tl.min(tl.where(prod == min_p[:, None], j[None, :], 99), axis=1)
                score = tl.sum(prod, axis=1) - tl.where(nf != 0, 2.0 * min_p, 0.0) - n2q
                better = score > best_score
                best_score = tl.where(better, score, best_score)
                best_idx = tl.where(better, p_i, best_idx)
                best_nf = tl.where(better, nf, best_nf)
                best_mj = tl.where(better, mj, best_mj)
            p_sel = tl.load(
                top512_ptr + best_idx[:, None] * 8 + j[None, :],
                mask=is_miss[:, None],
                other=1.0,
            ).to(tl.float32)
            sn_final = sn ^ ((best_nf[:, None] != 0) & (j[None, :] == best_mj[:, None]))
            ms7 = tl.sum(tl.where(j[None, :] < 7, sn_final.to(tl.int32) << j[None, :], 0), axis=1)
            code = tl.where(is_miss, best_idx | (ms7 << 9), code)
            q_out = tl.where(is_miss[:, None], 0.5 * tl.where(sn_final, -p_sel, p_sel), q_out)

        tl.store(codes_ptr + r, code.to(tl.uint16), mask=rmask)
        tl.store(q_ptr + offs, q_out, mask=rmask[:, None])


def e8p_batched_gemm_triton(
    x_rot: torch.Tensor,
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
    lut_packed: Optional[torch.Tensor] = None,
    root_lut_packed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused L1-resident batched E8P decode-GEMM (M = 2..64) sharing weight loads across BLOCK_M."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    orig_shape = x_rot.shape
    k = orig_shape[-1]
    n_groups = scales_t.shape[0]
    n = scales_t.shape[1]
    x_2d = x_rot.contiguous().reshape(-1, k)
    m = x_2d.shape[0]

    if lut_packed is None:
        _, _, lut_packed, _ = get_e8p_tables(x_rot.device)
    if root_lut_packed is None:
        _, root_lut_packed, _ = get_e8_root_tables(x_rot.device)

    # Pick tight power-of-2 BLOCK_M to avoid wasted lanes while keeping register footprint <= 16 regs/thread
    if m <= 4:
        block_m = 4
        block_n = 64 if n >= 1024 else 32
        num_warps = 4
    elif m <= 8:
        block_m = 8
        block_n = 64 if n >= 1024 else 32
        num_warps = 4
    else:
        block_m = 16
        block_n = 32
        num_warps = 4

    # Use split_k=2 only when grid_n * grid_m is small enough to underutilize SMs
    grid_n = triton.cdiv(n, block_n)
    grid_m = triton.cdiv(m, block_m)
    split_k = 2 if (grid_n * grid_m < 80 and n_groups >= 8) else 1
    split_k = max(1, min(split_k, n_groups))
    g_per_split = (n_groups + split_k - 1) // split_k

    has_bias = bias is not None and split_k == 1
    aux_arg = aux_t if aux_t is not None else primary_t
    grid = (grid_n, split_k, grid_m)

    if split_k == 1:
        out = torch.empty((m, n), device=x_rot.device, dtype=x_rot.dtype)
        bias_arg = bias if has_bias else out
        target = out
    else:
        partial = torch.empty((split_k, m, n), device=x_rot.device, dtype=torch.float32)
        bias_arg = partial
        target = partial

    _e8p_batched_gemm_kernel[grid](
        x_2d,
        primary_t,
        aux_arg,
        scales_t,
        bias_arg,
        lut_packed,
        root_lut_packed,
        target,
        m,
        n,
        k,
        n_groups,
        g_per_split,
        HAS_BIAS=has_bias,
        BITS=bits,
        GROUP_K8=group_size // 8,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        ALPHA3=E8P_ALPHA3,
        ALPHA4=E8P_ALPHA4,
        num_warps=num_warps,
    )

    if split_k == 1:
        return out.reshape(*orig_shape[:-1], n)
    res = partial.sum(dim=0)
    if bias is not None:
        res = res + bias.float()
    return res.to(x_rot.dtype).reshape(*orig_shape[:-1], n)


def e8p_gemv_triton(
    x_rot: torch.Tensor,
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
    lut_packed: Optional[torch.Tensor] = None,
    root_lut_packed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast L1-resident E8P Triton GEMV (M=1) or fused batched decode-GEMM (M>=2)."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    orig_shape = x_rot.shape
    k = orig_shape[-1]
    x_2d = x_rot.contiguous().reshape(-1, k)
    m = x_2d.shape[0]

    # Route batched decode (M >= 2) to the fused BLOCK_M tile kernel so weights are read ONCE!
    if m >= 2:
        return e8p_batched_gemm_triton(
            x_rot,
            primary_t,
            aux_t,
            scales_t,
            bits=bits,
            group_size=group_size,
            bias=bias,
            lut_packed=lut_packed,
            root_lut_packed=root_lut_packed,
        )

    n_groups = scales_t.shape[0]
    n = scales_t.shape[1]

    if lut_packed is None:
        _, _, lut_packed, _ = get_e8p_tables(x_rot.device)
    if root_lut_packed is None:
        _, root_lut_packed, _ = get_e8_root_tables(x_rot.device)

    # Always use BLOCK_N=128 (exact 128-byte coalesced cache lines for uint8 aux_t & uint16 primary_t)
    # whenever N >= 1024, and dynamically scale split_k to saturate the device's actual SM count
    # (40 SMs on T4 -> 80/128 blocks; 108 on A100 -> 216/324 blocks; 132 on H100 -> 264/396 blocks).
    if n < 1024:
        block_n = 64
        num_warps = 2
    else:
        block_n = 128
        num_warps = 4
    grid_n = triton.cdiv(n, block_n)
    sm_count = _device_sm_count(x_rot.device)
    min_grid_n = max(80, 2 * sm_count)
    if grid_n >= min_grid_n:
        split_k = 1
    else:
        target_blocks = max(128, 3 * sm_count) if k >= 8192 else min_grid_n
        max_split = 16 if sm_count >= 80 else 8
        split_k = min(max_split, max(1, (target_blocks + grid_n - 1) // grid_n))
    split_k = max(1, min(split_k, n_groups))
    g_per_split = (n_groups + split_k - 1) // split_k

    has_bias = bias is not None and split_k == 1
    aux_arg = aux_t if aux_t is not None else primary_t
    grid = (triton.cdiv(n, block_n), split_k, m)

    if split_k == 1:
        out = torch.empty((m, n), device=x_rot.device, dtype=x_rot.dtype)
        bias_arg = bias if has_bias else out
        target = out
    else:
        partial = torch.empty((split_k, m, n), device=x_rot.device, dtype=torch.float32)
        bias_arg = partial
        target = partial

    _e8p_gemv_kernel[grid](
        x_2d,
        primary_t,
        aux_arg,
        scales_t,
        bias_arg,
        lut_packed,
        root_lut_packed,
        target,
        n,
        k,
        n_groups,
        g_per_split,
        HAS_BIAS=has_bias,
        BITS=bits,
        GROUP_K8=group_size // 8,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        ALPHA3=E8P_ALPHA3,
        ALPHA4=E8P_ALPHA4,
        num_warps=num_warps,
    )

    if split_k == 1:
        return out.reshape(*orig_shape[:-1], n)
    res = partial.sum(dim=0)
    if bias is not None:
        res = res + bias.float()
    return res.to(x_rot.dtype).reshape(*orig_shape[:-1], n)


def e8p_dequant_triton(
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype = torch.float16,
    lut_packed: Optional[torch.Tensor] = None,
    root_lut_packed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantize coalesced E8P weight buffers to (N, K) on CUDA via Triton."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    n_groups = scales_t.shape[0]
    n = scales_t.shape[1]
    k = n_groups * group_size
    k8 = k // 8
    block_n = 128 if n >= 128 else 64
    out = torch.empty((n, k), device=primary_t.device, dtype=out_dtype)

    if lut_packed is None:
        _, _, lut_packed, _ = get_e8p_tables(primary_t.device)
    if root_lut_packed is None:
        _, root_lut_packed, _ = get_e8_root_tables(primary_t.device)
    aux_arg = aux_t if aux_t is not None else primary_t

    _e8p_dequant_kernel[(triton.cdiv(n, block_n), k8)](
        primary_t,
        aux_arg,
        scales_t,
        lut_packed,
        root_lut_packed,
        out,
        n,
        k,
        BITS=bits,
        GROUP_K8=group_size // 8,
        BLOCK_N=block_n,
        ALPHA3=E8P_ALPHA3,
        ALPHA4=E8P_ALPHA4,
        num_warps=4,
    )
    return out


def e8p_dequant_t_triton(
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype = torch.float16,
    lut_packed: Optional[torch.Tensor] = None,
    root_lut_packed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dequantize coalesced E8P weight buffers to transposed W_rot^T (K, N) with coalesced stores."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    n_groups = scales_t.shape[0]
    n = scales_t.shape[1]
    k = n_groups * group_size
    k8 = k // 8
    block_n = 128 if n >= 128 else 64
    out_t = torch.empty((k, n), device=primary_t.device, dtype=out_dtype)

    if lut_packed is None:
        _, _, lut_packed, _ = get_e8p_tables(primary_t.device)
    if root_lut_packed is None:
        _, root_lut_packed, _ = get_e8_root_tables(primary_t.device)
    aux_arg = aux_t if aux_t is not None else primary_t

    _e8p_dequant_t_kernel[(triton.cdiv(n, block_n), k8)](
        primary_t,
        aux_arg,
        scales_t,
        lut_packed,
        root_lut_packed,
        out_t,
        n,
        BITS=bits,
        GROUP_K8=group_size // 8,
        BLOCK_N=block_n,
        ALPHA3=E8P_ALPHA3,
        ALPHA4=E8P_ALPHA4,
        num_warps=4,
    )
    return out_t


def encode_e8p_16bit_triton(x8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode CUDA (..., 8) float vectors into bit-exact 16-bit E8P codewords via Triton."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    if x8.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {x8.shape[-1]}")
    orig_shape = x8.shape
    flat = x8.float().reshape(-1, 8).contiguous()
    n = flat.shape[0]
    top512, pat_par, _, lut_n2 = get_e8p_tables(flat.device)
    k2i = _get_key_to_idx(flat.device)
    codes = torch.empty((n,), dtype=torch.uint16, device=flat.device)
    q_out = torch.empty((n, 8), dtype=torch.float32, device=flat.device)
    block_n = 64
    _e8p_encode_16bit_kernel[(triton.cdiv(n, block_n),)](
        flat,
        codes,
        q_out,
        k2i,
        top512,
        pat_par,
        lut_n2,
        n,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return codes.reshape(orig_shape[:-1]), q_out.reshape(orig_shape)
