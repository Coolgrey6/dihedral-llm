"""Fused Zero-Materialization Triton CUDA Attention for Real Bit-Packed PackedE8KVCache.

Eliminates FP16 KV materialization during autoregressive decode (M = 1) by factoring
the orthogonal inverse Randomized Walsh-Hadamard Transform (RHT) completely OUTSIDE
the inner dot-product and weighted-sum reductions:

  1. Keys (KIVI per-channel, block size G = k_group_size):
       K_blk^T = mean * 1_G^T + (diag(inv_scale) @ Q_e8p) @ R_G^T
       => q^T K_blk^T = (q^T mean) * 1_G^T + (sum_d (q_d * inv_scale_d) * Q_e8p[d,:]) @ R_G^T
     * Zero FP16 K tensor materialized in HBM (~7.1x fewer HBM reads at 2-bit).
     * 128x fewer inverse RHT operations (one GxG matmul on logits instead of D per block).
     * GQA-native: all `GQA_GROUP` query heads sharing a KV head read `k_codes` ONCE!

  2. Values (per-token along head_dim D):
       V_t = mean_t * 1_D^T + (inv_scale_t * Q_e8p[t,:]) @ R_D^T
       => sum_t p_t V_t = (sum_t p_t mean_t) * 1_D^T + (sum_t (p_t * inv_scale_t) * Q_e8p[t,:]) @ R_D^T
     * Zero FP16 V tensor materialized in HBM (~7.8x fewer HBM reads at 2-bit).
     * T-fold fewer inverse RHT operations (one DxD matmul per head instead of T!).
     * Split-T parallelism saturates GPU SMs at 4K-32K+ context lengths.

Provides bit-exact PyTorch factored-RHT fallbacks on CPU / Apple MPS and fused
L1-LUT Triton CUDA kernels on NVIDIA GPUs.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .e8_kv_packed import PackedE8KVCache
from .e8_quant import rht_inverse
from .e8_triton import HAS_TRITON, triton_available
from .e8p_codec import (
    E8P_ALPHA3,
    decode_e8_root_8bit,
    decode_e8p_16bit,
    get_e8_root_tables,
    get_e8p_tables,
)

if HAS_TRITON:
    import triton
    import triton.language as tl

    from .e8p_triton import _e8p_unpack_2x, _e8root_unpack_2x

    @triton.jit
    def _e8p_kv_qk_rot_kernel(
        q_ptr,          # (B * H_kv * GQA_GROUP, D) fp16/fp32
        k_codes_ptr,    # (B * H_kv, N_BLOCKS, G8, D) uint16 — unit stride along D!
        k_aux_ptr,      # (B * H_kv, N_BLOCKS, G8, D) uint8 (dummy if BITS==2)
        k_scales_ptr,   # (B * H_kv, N_BLOCKS, D) fp16
        k_means_ptr,    # (B * H_kv, N_BLOCKS, D) fp16 (dummy if not HAS_MEAN)
        lut_ptr,        # (512,) int32
        root_lut_ptr,   # (256,) int32
        out_rot_ptr,    # (B * H_kv * GQA_GROUP, N_BLOCKS, G) fp32
        out_mean_ptr,   # (B * H_kv * GQA_GROUP, N_BLOCKS) fp32
        N_BLOCKS,
        D: tl.constexpr,
        G8: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        GQA_PAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BITS: tl.constexpr,
        HAS_MEAN: tl.constexpr,
        ALPHA3: tl.constexpr,
    ):
        """Fused GQA Q @ K_packed^T in rotated domain (reads packed K ONCE per KV head)."""
        pid_blk = tl.program_id(0)
        pid_bh = tl.program_id(1)

        d_offs = tl.arange(0, BLOCK_D)
        mask_d = d_offs < D
        g_offs = tl.arange(0, GQA_PAD)
        mask_g = g_offs < GQA_GROUP

        # Load query heads sharing this KV head: (GQA_PAD, BLOCK_D)
        q_head_base = pid_bh * GQA_GROUP + g_offs
        q_ptrs = q_ptr + q_head_base[:, None] * D + d_offs[None, :]
        q_mat = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

        blk_base_d = (pid_bh * N_BLOCKS + pid_blk) * D
        # Fold 0.5 factor from 2*q_e8p into scale once per channel!
        sc_half = tl.load(k_scales_ptr + blk_base_d + d_offs, mask=mask_d, other=0.0).to(tl.float32) * 0.5
        qs = q_mat * sc_half[None, :]  # (GQA_PAD, BLOCK_D)

        if HAS_MEAN:
            mn = tl.load(k_means_ptr + blk_base_d + d_offs, mask=mask_d, other=0.0).to(tl.float32)
            mean_dot = tl.sum(q_mat * mn[None, :], axis=1)  # (GQA_PAD,)
            tl.store(out_mean_ptr + q_head_base * N_BLOCKS + pid_blk, mean_dot, mask=mask_g)

        G = G8 * 8
        blk_base_k8d = (pid_bh * N_BLOCKS + pid_blk) * G8 * D
        out_head_base = (q_head_base * N_BLOCKS + pid_blk) * G

        for k8 in range(0, G8):
            off = blk_base_k8d + k8 * D + d_offs
            raw = tl.load(k_codes_ptr + off, mask=mask_d, other=0).to(tl.uint32)
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_2x(raw, lut_ptr)
            if BITS == 3:
                c2 = tl.load(k_aux_ptr + off, mask=mask_d, other=0).to(tl.uint32)
                r0, r1, r2, r3, r4, r5, r6, r7 = _e8root_unpack_2x(c2, root_lut_ptr, ALPHA3)
                q0 = q0 + r0
                q1 = q1 + r1
                q2 = q2 + r2
                q3 = q3 + r3
                q4 = q4 + r4
                q5 = q5 + r5
                q6 = q6 + r6
                q7 = q7 + r7

            # Dot all GQA query heads simultaneously against the decoded 8D K block
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 0, tl.sum(qs * q0[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 1, tl.sum(qs * q1[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 2, tl.sum(qs * q2[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 3, tl.sum(qs * q3[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 4, tl.sum(qs * q4[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 5, tl.sum(qs * q5[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 6, tl.sum(qs * q6[None, :], axis=1), mask=mask_g)
            tl.store(out_rot_ptr + out_head_base + k8 * 8 + 7, tl.sum(qs * q7[None, :], axis=1), mask=mask_g)

    @triton.jit
    def _e8p_kv_pv_rot_kernel(
        probs_ptr,      # (B * H_kv * GQA_GROUP, T) fp32
        v_codes_ptr,    # (B * H_kv, T, D8) uint16
        v_aux_ptr,      # (B * H_kv, T, D8) uint8 (dummy if BITS==2)
        v_scales_ptr,   # (B * H_kv, T) fp16
        lut_ptr,        # (512,) int32
        root_lut_ptr,   # (256,) int32
        out_partial_ptr,# (SPLIT_T, B * H_kv * GQA_GROUP, D) fp32
        T,
        T_PER_SPLIT,
        D8: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        GQA_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BITS: tl.constexpr,
        ALPHA3: tl.constexpr,
    ):
        """Fused GQA probs @ V_packed in rotated domain (Split-T parallel, zero FP16 V)."""
        pid_bh = tl.program_id(0)
        pid_d8 = tl.program_id(1)
        pid_st = tl.program_id(2)

        t_start = pid_st * T_PER_SPLIT
        t_end = tl.minimum(t_start + T_PER_SPLIT, T)

        g_offs = tl.arange(0, GQA_PAD)
        mask_g = g_offs < GQA_GROUP
        q_head_base = pid_bh * GQA_GROUP + g_offs

        a0 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a1 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a2 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a3 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a4 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a5 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a6 = tl.zeros((GQA_PAD,), dtype=tl.float32)
        a7 = tl.zeros((GQA_PAD,), dtype=tl.float32)

        v_base = pid_bh * T * D8
        sc_base = pid_bh * T
        t_local = tl.arange(0, BLOCK_T)

        t_cur = t_start
        while t_cur < t_end:
            t_offs = t_cur + t_local
            mask_t = t_offs < t_end

            # Load scale * 0.5 once per token: (BLOCK_T,)
            sc_half = tl.load(v_scales_ptr + sc_base + t_offs, mask=mask_t, other=0.0).to(tl.float32) * 0.5
            # Load attention probs for all GQA query heads: (GQA_PAD, BLOCK_T)
            p_mat = tl.load(
                probs_ptr + q_head_base[:, None] * T + t_offs[None, :],
                mask=mask_g[:, None] & mask_t[None, :],
                other=0.0,
            ).to(tl.float32)
            ps = p_mat * sc_half[None, :]  # (GQA_PAD, BLOCK_T)

            v_off = v_base + t_offs * D8 + pid_d8
            raw = tl.load(v_codes_ptr + v_off, mask=mask_t, other=0).to(tl.uint32)
            q0, q1, q2, q3, q4, q5, q6, q7 = _e8p_unpack_2x(raw, lut_ptr)
            if BITS == 3:
                c2 = tl.load(v_aux_ptr + v_off, mask=mask_t, other=0).to(tl.uint32)
                r0, r1, r2, r3, r4, r5, r6, r7 = _e8root_unpack_2x(c2, root_lut_ptr, ALPHA3)
                q0 = q0 + r0
                q1 = q1 + r1
                q2 = q2 + r2
                q3 = q3 + r3
                q4 = q4 + r4
                q5 = q5 + r5
                q6 = q6 + r6
                q7 = q7 + r7

            a0 += tl.sum(ps * q0[None, :], axis=1)
            a1 += tl.sum(ps * q1[None, :], axis=1)
            a2 += tl.sum(ps * q2[None, :], axis=1)
            a3 += tl.sum(ps * q3[None, :], axis=1)
            a4 += tl.sum(ps * q4[None, :], axis=1)
            a5 += tl.sum(ps * q5[None, :], axis=1)
            a6 += tl.sum(ps * q6[None, :], axis=1)
            a7 += tl.sum(ps * q7[None, :], axis=1)
            t_cur += BLOCK_T

        D = D8 * 8
        total_q_heads = tl.num_programs(0) * GQA_GROUP
        out_base = (pid_st * total_q_heads + q_head_base) * D + pid_d8 * 8
        tl.store(out_partial_ptr + out_base + 0, a0, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 1, a1, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 2, a2, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 3, a3, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 4, a4, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 5, a5, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 6, a6, mask=mask_g)
        tl.store(out_partial_ptr + out_base + 7, a7, mask=mask_g)


def _packed_qk_scores_torch(
    q: torch.Tensor,
    k_codes_t: torch.Tensor,
    k_aux_t: Optional[torch.Tensor],
    k_scales: torch.Tensor,
    k_means: Optional[torch.Tensor],
    bits: int,
    k_group_size: int,
    k_seed: int,
) -> torch.Tensor:
    """Factored-RHT PyTorch reference for Q @ K_packed^T (runs on CPU / MPS / CUDA)."""
    bsz, h_q, d = q.shape
    _, h_kv, n_blocks, g8, _ = k_codes_t.shape
    gqa = h_q // h_kv
    q_gqa = q.float().view(bsz, h_kv, gqa, d)

    # Decode packed uint16 (+ uint8) -> (B, H_kv, n_blocks, G8, D, 8) -> (B, H_kv, n_blocks, D, G)
    # Note: decode_e8p_16bit operates on uint16; keep CPU fallback if MPS lacks uint16 ops
    q_dec = decode_e8p_16bit(k_codes_t)
    if bits == 3 and k_aux_t is not None:
        q_dec = q_dec + E8P_ALPHA3 * decode_e8_root_8bit(k_aux_t)
    # q_dec: (B, H_kv, n_blocks, G8, D, 8) -> permute to (B, H_kv, n_blocks, D, G8*8)
    q_dec = q_dec.permute(0, 1, 2, 4, 3, 5).reshape(bsz, h_kv, n_blocks, d, k_group_size)
    # Factor R^T outside the D-reduction!
    # qs: (B, H_kv, n_blocks, GQA, D)
    qs = q_gqa.unsqueeze(2) * k_scales.float().unsqueeze(3)
    s_rot = torch.einsum("bhngd,bhndk->bhngk", qs, q_dec)  # (B, H_kv, n_blocks, GQA, G)
    scores = rht_inverse(s_rot, block_size=k_group_size, seed=k_seed)
    if k_means is not None:
        mean_dot = torch.einsum("bhgd,bhnd->bhng", q_gqa, k_means.float())
        scores = scores + mean_dot.unsqueeze(-1)
    # Permute to (B, H_kv, GQA, n_blocks, G) -> (B, H_q, n_blocks * G)
    return scores.permute(0, 1, 3, 2, 4).reshape(bsz, h_q, n_blocks * k_group_size)


def _packed_pv_out_torch(
    probs: torch.Tensor,
    v_codes: torch.Tensor,
    v_aux: Optional[torch.Tensor],
    v_scales: torch.Tensor,
    v_means: Optional[torch.Tensor],
    bits: int,
    head_dim: int,
    v_seed: int,
) -> torch.Tensor:
    """Factored-RHT PyTorch reference for probs @ V_packed (runs on CPU / MPS / CUDA)."""
    bsz, h_q, t_len = probs.shape
    _, h_kv, _, d8 = v_codes.shape
    gqa = h_q // h_kv
    p_gqa = probs.float().view(bsz, h_kv, gqa, t_len)

    v_dec = decode_e8p_16bit(v_codes)
    if bits == 3 and v_aux is not None:
        v_dec = v_dec + E8P_ALPHA3 * decode_e8_root_8bit(v_aux)
    v_dec = v_dec.reshape(bsz, h_kv, t_len, head_dim)

    ps = p_gqa * v_scales.float().unsqueeze(2)  # (B, H_kv, GQA, T)
    o_rot = torch.einsum("bhgt,bhtd->bhgd", ps, v_dec)  # (B, H_kv, GQA, D)
    out = rht_inverse(o_rot, block_size=head_dim, seed=v_seed)
    if v_means is not None:
        mean_acc = torch.einsum("bhgt,bht->bhg", p_gqa, v_means.float())
        out = out + mean_acc.unsqueeze(-1)
    return out.reshape(bsz, h_q, head_dim)


def packed_e8p_qk_scores(
    q: torch.Tensor,
    k_codes_t: torch.Tensor,
    k_aux_t: Optional[torch.Tensor],
    k_scales: torch.Tensor,
    k_means: Optional[torch.Tensor],
    bits: int,
    k_group_size: int,
    k_seed: int,
) -> torch.Tensor:
    """Compute exact attention logits Q @ K_packed^T without materializing FP16 K.

    Args:
        q: (B, H_q, D) single-token decode query.
        k_codes_t: (B, H_kv, n_blocks, k_group_size // 8, D) uint16 (unit-stride on D).
        k_aux_t: (B, H_kv, n_blocks, k_group_size // 8, D) uint8 or None.
        k_scales: (B, H_kv, n_blocks, D) float16.
        k_means: (B, H_kv, n_blocks, D) float16 or None.
    Returns:
        scores: (B, H_q, n_blocks * k_group_size) float32.
    """
    bsz, h_q, d = q.shape
    _, h_kv, n_blocks, g8, _ = k_codes_t.shape
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a multiple of H_kv ({h_kv})")
    gqa = h_q // h_kv

    if triton_available() and q.is_cuda and k_codes_t.is_cuda:
        _, lut_packed, _ = get_e8p_tables(q.device)
        _, root_lut_packed, _ = get_e8_root_tables(q.device)
        q_c = q.contiguous()
        k_codes_c = k_codes_t.contiguous()
        k_aux_c = k_aux_t.contiguous() if k_aux_t is not None else k_codes_c
        k_scales_c = k_scales.contiguous()
        has_mean = k_means is not None
        k_means_c = k_means.contiguous() if has_mean else k_scales_c

        out_rot = torch.empty((bsz * h_q, n_blocks, k_group_size), device=q.device, dtype=torch.float32)
        out_mean = (
            torch.empty((bsz * h_q, n_blocks), device=q.device, dtype=torch.float32)
            if has_mean
            else torch.empty((1,), device=q.device, dtype=torch.float32)
        )
        grid = (n_blocks, bsz * h_kv)
        block_d = triton.next_power_of_2(d)
        gqa_pad = triton.next_power_of_2(gqa)
        _e8p_kv_qk_rot_kernel[grid](
            q_c,
            k_codes_c,
            k_aux_c,
            k_scales_c,
            k_means_c,
            lut_packed,
            root_lut_packed,
            out_rot,
            out_mean,
            n_blocks,
            D=d,
            G8=g8,
            GQA_GROUP=gqa,
            GQA_PAD=gqa_pad,
            BLOCK_D=block_d,
            BITS=bits,
            HAS_MEAN=has_mean,
            ALPHA3=E8P_ALPHA3,
            num_warps=4 if block_d >= 128 else 2,
        )
        scores = rht_inverse(out_rot, block_size=k_group_size, seed=k_seed)
        if has_mean:
            scores = scores + out_mean.unsqueeze(-1)
        return scores.reshape(bsz, h_q, n_blocks * k_group_size)

    return _packed_qk_scores_torch(q, k_codes_t, k_aux_t, k_scales, k_means, bits, k_group_size, k_seed)


def packed_e8p_pv_out(
    probs: torch.Tensor,
    v_codes: torch.Tensor,
    v_aux: Optional[torch.Tensor],
    v_scales: torch.Tensor,
    v_means: Optional[torch.Tensor],
    bits: int,
    head_dim: int,
    v_seed: int,
) -> torch.Tensor:
    """Compute exact attention output probs @ V_packed without materializing FP16 V.

    Args:
        probs: (B, H_q, T_packed) float32 attention weights for the packed V segment.
        v_codes: (B, H_kv, T_packed, D // 8) uint16.
        v_aux: (B, H_kv, T_packed, D // 8) uint8 or None.
        v_scales: (B, H_kv, T_packed) float16.
        v_means: (B, H_kv, T_packed) float16 or None.
    Returns:
        out: (B, H_q, D) float32.
    """
    bsz, h_q, t_len = probs.shape
    _, h_kv, _, d8 = v_codes.shape
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be a multiple of H_kv ({h_kv})")
    gqa = h_q // h_kv

    if triton_available() and probs.is_cuda and v_codes.is_cuda:
        _, lut_packed, _ = get_e8p_tables(probs.device)
        _, root_lut_packed, _ = get_e8_root_tables(probs.device)
        p_c = probs.float().contiguous()
        v_codes_c = v_codes.contiguous()
        v_aux_c = v_aux.contiguous() if v_aux is not None else v_codes_c
        v_scales_c = v_scales.contiguous()

        block_t = 64
        split_t = min(8, max(1, (t_len + 511) // 512))
        t_per_split = (t_len + split_t - 1) // split_t
        out_partial = torch.empty((split_t, bsz * h_q, head_dim), device=probs.device, dtype=torch.float32)
        gqa_pad = triton.next_power_of_2(gqa)
        grid = (bsz * h_kv, d8, split_t)
        _e8p_kv_pv_rot_kernel[grid](
            p_c,
            v_codes_c,
            v_aux_c,
            v_scales_c,
            lut_packed,
            root_lut_packed,
            out_partial,
            t_len,
            t_per_split,
            D8=d8,
            GQA_GROUP=gqa,
            GQA_PAD=gqa_pad,
            BLOCK_T=block_t,
            BITS=bits,
            ALPHA3=E8P_ALPHA3,
            num_warps=2,
        )
        o_rot = out_partial.sum(dim=0).reshape(bsz, h_q, head_dim)
        out = rht_inverse(o_rot, block_size=head_dim, seed=v_seed)
        if v_means is not None:
            p_gqa = p_c.view(bsz, h_kv, gqa, t_len)
            mean_acc = torch.einsum("bhgt,bht->bhg", p_gqa, v_means.float()).reshape(bsz, h_q, 1)
            out = out + mean_acc
        return out

    return _packed_pv_out_torch(probs, v_codes, v_aux, v_scales, v_means, bits, head_dim, v_seed)


@torch.no_grad()
def packed_e8p_kv_attention(
    q: torch.Tensor,
    cache: PackedE8KVCache,
    layer_idx: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Drop-in zero-materialization single-token decode attention over `PackedE8KVCache`.

    Computes exact `softmax((q @ K^T) * scale) @ V` directly against the real bit-packed
    uint16 (+ uint8) E8P KV-cache (sinks + packed K blocks + K residual + packed V),
    matching full dequantize + `F.scaled_dot_product_attention` without allocating FP16 K/V.

    Args:
        q: (B, H_q, 1, D) or (B, H_q, D) single-token query tensor.
        cache: populated `PackedE8KVCache`.
        layer_idx: transformer layer index.
        scale: attention scaling factor (defaults to `1 / sqrt(D)`).
    Returns:
        out: same shape & dtype as `q`.
    """
    squeeze_t = q.ndim == 4
    if squeeze_t:
        if q.shape[2] != 1:
            raise ValueError(f"packed_e8p_kv_attention expects single-token decode (q_len=1), got {q.shape[2]}")
        q_3d = q.squeeze(2)
    else:
        q_3d = q

    bsz, h_q, head_dim = q_3d.shape
    st = cache.layers[layer_idx]
    h_kv = st.num_heads
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    gqa = h_q // h_kv
    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    q_f32 = q_3d.float()
    q_gqa = q_f32.view(bsz, h_kv, gqa, head_dim)

    # 1) Exact attention logits across [k_sink | k_packed_blocks | k_res]
    score_parts = []
    n_sink = 0
    if st.k_sink is not None:
        n_sink = int(st.k_sink.shape[-2])
        s_sink = torch.einsum("bhgd,bhtd->bhgt", q_gqa, st.k_sink.float()).reshape(bsz, h_q, n_sink)
        score_parts.append(s_sink)

    k_codes_t, k_aux_t, k_scales, k_means = cache.get_contiguous_packed_keys(layer_idx)
    if k_codes_t is not None:
        assert k_scales is not None
        k_seed = cache.seed + 2 * layer_idx
        s_packed = packed_e8p_qk_scores(
            q_3d,
            k_codes_t,
            k_aux_t,
            k_scales,
            k_means,
            bits=cache.bits,
            k_group_size=cache.k_group_size,
            k_seed=k_seed,
        )
        score_parts.append(s_packed)

    if st.k_res is not None:
        n_res = int(st.k_res.shape[-2])
        s_res = torch.einsum("bhgd,bhtd->bhgt", q_gqa, st.k_res.float()).reshape(bsz, h_q, n_res)
        score_parts.append(s_res)

    logits = torch.cat(score_parts, dim=-1) * inv_sqrt_d  # (B, H_q, T_total)
    probs = torch.softmax(logits, dim=-1)

    # 2) Exact attention output across [v_sink | v_packed]
    out = torch.zeros((bsz, h_q, head_dim), device=q.device, dtype=torch.float32)
    if st.v_sink is not None and n_sink > 0:
        p_sink = probs[:, :, :n_sink].view(bsz, h_kv, gqa, n_sink)
        out = out + torch.einsum("bhgt,bhtd->bhgd", p_sink, st.v_sink.float()).reshape(bsz, h_q, head_dim)

    if st.v_codes is not None:
        assert st.v_scales is not None
        p_tail = probs[:, :, n_sink:]
        v_seed = cache.seed + 2 * layer_idx + 1
        out = out + packed_e8p_pv_out(
            p_tail,
            st.v_codes,
            st.v_aux,
            st.v_scales,
            st.v_means,
            bits=cache.bits,
            head_dim=head_dim,
            v_seed=v_seed,
        )

    out = out.to(q.dtype)
    return out.unsqueeze(2) if squeeze_t else out
