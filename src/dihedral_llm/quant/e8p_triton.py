"""Ultra-fast L1-resident 2 KiB E8P & Residual-E8 Triton CUDA kernels.

Eliminates the Tesla T4 FP32 ALU bottleneck measured on online Voronoi decoding:
  - 2-bit: 1x L1 load from 2 KiB E8P table + XOR parity + 8 sign-mag FMAs
  - 3-bit: 1x E8P table load (2 KiB) + 1x E8 root table load (1 KiB)
  - 4-bit: 2x E8P table loads from the exact same 2 KiB table

Uses a non-unrolled `range(0, GROUP_K8)` loop to keep register count low and
avoid local-memory spills on T4/A100/H100 GPUs.
"""

from __future__ import annotations

from typing import Optional

import torch

from .e8_triton import HAS_TRITON, triton_available
from .e8p_codec import E8P_ALPHA3, E8P_ALPHA4, get_e8_root_tables, get_e8p_tables

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _e8p_dot_8(code_u32, lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7):
        """Decode 16-bit E8P codeword via 2 KiB L1 LUT and dot with x0..x7."""
        idx = code_u32 & 0x1FF
        sgn = (code_u32 >> 9) & 0x7F
        entry = tl.load(lut_ptr + idx).to(tl.uint32)

        # 8th sign bit derived by exact parity -> sum(2*q) == 0 (mod 4)
        p7 = (
            (entry >> 16)
            ^ sgn
            ^ (sgn >> 1)
            ^ (sgn >> 2)
            ^ (sgn >> 3)
            ^ (sgn >> 4)
            ^ (sgn >> 5)
            ^ (sgn >> 6)
        ) & 1

        q0 = (1.0 - 2.0 * (sgn & 1).to(tl.float32)) * ((entry & 3).to(tl.float32) + 0.5)
        q1 = (1.0 - 2.0 * ((sgn >> 1) & 1).to(tl.float32)) * (((entry >> 2) & 3).to(tl.float32) + 0.5)
        q2 = (1.0 - 2.0 * ((sgn >> 2) & 1).to(tl.float32)) * (((entry >> 4) & 3).to(tl.float32) + 0.5)
        q3 = (1.0 - 2.0 * ((sgn >> 3) & 1).to(tl.float32)) * (((entry >> 6) & 3).to(tl.float32) + 0.5)
        q4 = (1.0 - 2.0 * ((sgn >> 4) & 1).to(tl.float32)) * (((entry >> 8) & 3).to(tl.float32) + 0.5)
        q5 = (1.0 - 2.0 * ((sgn >> 5) & 1).to(tl.float32)) * (((entry >> 10) & 3).to(tl.float32) + 0.5)
        q6 = (1.0 - 2.0 * ((sgn >> 6) & 1).to(tl.float32)) * (((entry >> 12) & 3).to(tl.float32) + 0.5)
        q7 = (1.0 - 2.0 * p7.to(tl.float32)) * (((entry >> 14) & 3).to(tl.float32) + 0.5)

        return (
            x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
            + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7
        )

    @triton.jit
    def _e8root_dot_8(code_u32, root_lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7, scale_c: tl.constexpr):
        """Decode 8-bit E8 root index via 1 KiB L1 LUT and dot with x0..x7."""
        entry = tl.load(root_lut_ptr + (code_u32 & 0xFF)).to(tl.uint32)
        q0 = (((entry) & 7).to(tl.float32) - 2.0) * scale_c
        q1 = (((entry >> 3) & 7).to(tl.float32) - 2.0) * scale_c
        q2 = (((entry >> 6) & 7).to(tl.float32) - 2.0) * scale_c
        q3 = (((entry >> 9) & 7).to(tl.float32) - 2.0) * scale_c
        q4 = (((entry >> 12) & 7).to(tl.float32) - 2.0) * scale_c
        q5 = (((entry >> 15) & 7).to(tl.float32) - 2.0) * scale_c
        q6 = (((entry >> 18) & 7).to(tl.float32) - 2.0) * scale_c
        q7 = (((entry >> 21) & 7).to(tl.float32) - 2.0) * scale_c
        return (
            x0 * q0 + x1 * q1 + x2 * q2 + x3 * q3
            + x4 * q4 + x5 * q5 + x6 * q6 + x7 * q7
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
        ALPHA3_HALF: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Coalesced multi-row Split-K L1-LUT E8P GEMV kernel."""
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

                raw = tl.load(primary_ptr + k8 * N + n_offs, mask=mask_n, other=0).to(tl.uint32)
                if BITS == 2:
                    g_acc += _e8p_dot_8(raw, lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7)
                elif BITS == 3:
                    d1 = _e8p_dot_8(raw, lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7)
                    c2 = tl.load(aux_ptr + k8 * N + n_offs, mask=mask_n, other=0).to(tl.uint32)
                    d2 = _e8root_dot_8(c2, root_lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7, ALPHA3_HALF)
                    g_acc += d1 + d2
                else:
                    c1 = raw & 0xFFFF
                    c2 = (raw >> 16) & 0xFFFF
                    d1 = _e8p_dot_8(c1, lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7)
                    d2 = _e8p_dot_8(c2, lut_ptr, x0, x1, x2, x3, x4, x5, x6, x7)
                    g_acc += d1 + ALPHA4 * d2
            acc += g_acc * sc

        if SPLIT_K == 1:
            if HAS_BIAS:
                acc += tl.load(bias_ptr + n_offs, mask=mask_n, other=0.0).to(tl.float32)
            tl.store(out_ptr + pid_m * N + n_offs, acc, mask=mask_n)
        else:
            out_off = (pid_k * tl.num_programs(2) + pid_m) * N + n_offs
            tl.store(out_ptr + out_off, acc, mask=mask_n)

    @triton.jit
    def _e8p_unpack_8(code_u32, lut_ptr):
        idx = code_u32 & 0x1FF
        sgn = (code_u32 >> 9) & 0x7F
        entry = tl.load(lut_ptr + idx).to(tl.uint32)
        p7 = (
            (entry >> 16)
            ^ sgn
            ^ (sgn >> 1)
            ^ (sgn >> 2)
            ^ (sgn >> 3)
            ^ (sgn >> 4)
            ^ (sgn >> 5)
            ^ (sgn >> 6)
        ) & 1
        return (
            (1.0 - 2.0 * (sgn & 1).to(tl.float32)) * ((entry & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * ((sgn >> 1) & 1).to(tl.float32)) * (((entry >> 2) & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * ((sgn >> 2) & 1).to(tl.float32)) * (((entry >> 4) & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * ((sgn >> 3) & 1).to(tl.float32)) * (((entry >> 6) & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * ((sgn >> 4) & 1).to(tl.float32)) * (((entry >> 8) & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * ((sgn >> 5) & 1).to(tl.float32)) * (((entry >> 10) & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * ((sgn >> 6) & 1).to(tl.float32)) * (((entry >> 12) & 3).to(tl.float32) + 0.5),
            (1.0 - 2.0 * p7.to(tl.float32)) * (((entry >> 14) & 3).to(tl.float32) + 0.5),
        )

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
        ALPHA3_HALF: tl.constexpr,
        ALPHA4: tl.constexpr,
    ):
        """Materialize rotated weight matrix W_rot (N, K) from coalesced E8P buffers."""
        pid_n = tl.program_id(0)
        k8 = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = n_offs < N

        g = k8 // GROUP_K8
        sc = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
        raw = tl.load(primary_ptr + k8 * N + n_offs, mask=mask_n, other=0).to(tl.uint32)

        if BITS == 2:
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_8(raw, lut_ptr)
        elif BITS == 3:
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_8(raw, lut_ptr)
            c2 = tl.load(aux_ptr + k8 * N + n_offs, mask=mask_n, other=0).to(tl.uint32)
            re = tl.load(root_lut_ptr + (c2 & 0xFF)).to(tl.uint32)
            q0 += (((re) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q1 += (((re >> 3) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q2 += (((re >> 6) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q3 += (((re >> 9) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q4 += (((re >> 12) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q5 += (((re >> 15) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q6 += (((re >> 18) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
            q7 += (((re >> 21) & 7).to(tl.float32) - 2.0) * ALPHA3_HALF
        else:
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_8(raw & 0xFFFF, lut_ptr)
            r0, r1, r2, r3, r4, r5, r6, r7 = _e8p_unpack_8((raw >> 16) & 0xFFFF, lut_ptr)
            q0 += ALPHA4 * r0
            q1 += ALPHA4 * r1
            q2 += ALPHA4 * r2
            q3 += ALPHA4 * r3
            q4 += ALPHA4 * r4
            q5 += ALPHA4 * r5
            q6 += ALPHA4 * r6
            q7 += ALPHA4 * r7

        out_base = n_offs * K + k8 * 8
        tl.store(out_ptr + out_base + 0, q0 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 1, q1 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 2, q2 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 3, q3 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 4, q4 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 5, q5 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 6, q6 * sc, mask=mask_n)
        tl.store(out_ptr + out_base + 7, q7 * sc, mask=mask_n)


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
    """Fast L1-resident E8P Triton GEMV for small-batch CUDA decode."""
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

    # Eliminate split-K partial-sum & reduction launches on small KV-proj layers
    if n <= 1024:
        block_n = 32
        num_warps = 2
        split_k = 1
    elif n <= 4096:
        block_n = 64
        num_warps = 2
        split_k = 2
    else:
        block_n = 128
        num_warps = 4
        split_k = 1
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
        ALPHA3_HALF=0.5 * E8P_ALPHA3,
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
        ALPHA3_HALF=0.5 * E8P_ALPHA3,
        ALPHA4=E8P_ALPHA4,
        num_warps=4,
    )
    return out
