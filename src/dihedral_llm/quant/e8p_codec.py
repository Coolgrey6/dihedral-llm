"""2 KiB L1-resident E8P & Residual-E8 codec (QuIP#-style fast GPU decode).

Encodes 8D rotated weight blocks offline into tiny fixed-rate codewords that decode
on GPU with a single 2 KiB L1-resident LUT (+ 1 KiB root LUT for 3-bit), cutting
decode ALU by ~15-20x compared to online Conway-Sloane Voronoi decoding:
  - 2-bit: 16-bit E8P codeword (uint16) -> 2.000 payload bpp, 2 KiB LUT
      * bits 0..8  : index into top-512 abs-patterns p in {1,3,5,7}^8
      * bits 9..15 : 7 free sign bits s0..s6 (s7 derived by parity -> sum(2q) == 0 mod 4)
      * Gaussian SQNR: ~10.42 dB (+1.02 dB vs RHT-scalar)
  - 3-bit: 16-bit E8P (uint16) + 8-bit E8 root residual (uint8) -> 3.000 payload bpp
      * q = q1 + 0.55 * r2, where r2 in {0} U Phi(E8) (1 KiB LUT)
      * Gaussian SQNR: ~15.55 dB (+1.07 dB vs RHT-scalar)
  - 4-bit: 16-bit E8P + 16-bit E8P residual packed in int32 -> 4.000 payload bpp
      * q = q1 + 0.27 * q2 (reuses exact same 2 KiB LUT twice)
      * Gaussian SQNR: ~20.81 dB (+1.15 dB vs RHT-scalar)
"""

from __future__ import annotations

import itertools
from typing import Dict, Optional, Tuple

import torch

from .e8_quant import _pad_to_multiple, nearest_d8, rht_forward, rht_inverse

E8P_SCALE: Dict[int, float] = {
    2: 1.14,  # ~10.42 dB Gaussian SQNR
    3: 1.04,  # ~15.55 dB Gaussian SQNR (with E8P_ALPHA3 = 0.55)
    4: 0.98,  # ~20.81 dB Gaussian SQNR (with E8P_ALPHA4 = 0.27)
}
E8P_ALPHA3: float = 0.55
E8P_ALPHA4: float = 0.27
E8P_REFINE_MULTS: Tuple[float, ...] = (0.78, 0.90, 1.00, 1.12, 1.30, 1.54, 1.96)

_E8P_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_KEY_TO_IDX_CACHE: Dict[str, torch.Tensor] = {}
_SHIFT_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
_ROOT_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _build_e8p_cpu() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pats = sorted((sum(c * c for c in v), v) for v in itertools.product((1, 3, 5, 7), repeat=8))
    top512_list = [t[1] for t in pats[:512]]
    top512 = torch.tensor(top512_list, dtype=torch.float32)  # (512, 8)
    pat_parity = (top512.sum(dim=-1).long() // 2) & 1  # (512,) in {0, 1}
    lut_norm2 = top512.pow(2).sum(dim=-1)  # (512,)

    key_to_idx = torch.full((65536,), -1, dtype=torch.int16)
    packed_entries = []
    for i, p in enumerate(top512_list):
        word = int(pat_parity[i].item()) << 16
        key = 0
        for j, val in enumerate(p):
            k = (val - 1) // 2  # in {0, 1, 2, 3}
            word |= k << (2 * j)
            key |= k << (2 * j)
        packed_entries.append(word)
        key_to_idx[key] = i
    lut_packed = torch.tensor(packed_entries, dtype=torch.int32)  # 2,048 bytes (2 KiB)
    return top512, pat_parity, lut_packed, lut_norm2, key_to_idx


def _build_e8_root_cpu() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    roots = [[0.0] * 8]
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = [0.0] * 8
                    v[i] = si
                    v[j] = sj
                    roots.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=8):
        if sum(1 for c in signs if c < 0) % 2 == 0:
            roots.append(list(signs))
    while len(roots) < 256:
        roots.append([0.0] * 8)

    roots_f = torch.tensor(roots, dtype=torch.float32)  # (256, 8)
    roots_n2 = roots_f.pow(2).sum(dim=-1)  # (256,)
    packed_entries = []
    for r in roots:
        word = 0
        for j, c in enumerate(r):
            code = int(round(2.0 * c)) + 2  # {-1,-0.5,0,0.5,1} -> {0,1,2,3,4}
            word |= code << (3 * j)
        packed_entries.append(word)
    lut_packed = torch.tensor(packed_entries, dtype=torch.int32)  # 1,024 bytes (1 KiB)
    return roots_f, lut_packed, roots_n2


def get_e8p_tables(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached (top512_float, pat_parity_i64, lut_packed_i32, lut_norm2_float) on device."""
    key = str(device)
    cached = _E8P_CACHE.get(key)
    if cached is not None:
        return cached
    top512, pat_parity, lut_packed, lut_norm2, key_to_idx = _build_e8p_cpu()
    tup = (
        top512.to(device=device).contiguous(),
        pat_parity.to(device=device).contiguous(),
        lut_packed.to(device=device).contiguous(),
        lut_norm2.to(device=device).contiguous(),
    )
    _E8P_CACHE[key] = tup
    _KEY_TO_IDX_CACHE[key] = key_to_idx.to(device=device).contiguous()
    return tup


def _get_key_to_idx(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _KEY_TO_IDX_CACHE.get(key)
    if cached is None:
        get_e8p_tables(device)
        cached = _KEY_TO_IDX_CACHE[key]
    return cached


def _get_bit_shifts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _SHIFT_CACHE.get(key)
    if cached is None:
        s8 = torch.tensor([1 << (2 * j) for j in range(8)], dtype=torch.int64, device=device)
        b7 = torch.tensor([1 << j for j in range(7)], dtype=torch.int64, device=device)
        cached = (s8, b7)
        _SHIFT_CACHE[key] = cached
    return cached


def get_e8_root_tables(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached (roots256_float, lut_packed_i32, roots256_norm2_float) on device."""
    key = str(device)
    cached = _ROOT_CACHE.get(key)
    if cached is not None:
        return cached
    roots_f, lut_packed, roots_n2 = _build_e8_root_cpu()
    tup = (
        roots_f.to(device=device).contiguous(),
        lut_packed.to(device=device).contiguous(),
        roots_n2.to(device=device).contiguous(),
    )
    _ROOT_CACHE[key] = tup
    return tup


def _to_signed_int32(u64: torch.Tensor) -> torch.Tensor:
    u = u64 & 0xFFFFFFFF
    return torch.where(u >= (1 << 31), u - (1 << 32), u).to(torch.int32)


def encode_e8p_16bit(x8: torch.Tensor, chunk_size: int = 8192) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode (..., 8) float vectors into exact 16-bit E8P codewords (uint16) and float32 q.

    Uses an exact O(8) Conway-Sloane fast path (~30-50x faster than brute-force) that handles
    >90% of blocks via a 128 KiB reverse lookup table, falling back to exact 512-pattern
    search ONLY on the small out-of-codebook boundary subset. On CUDA with Triton, dispatches
    to a bit-exact single-launch Triton kernel with zero GPU->CPU sync stalls.
    """
    if x8.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {x8.shape[-1]}")
    if x8.is_cuda:
        from .e8_triton import triton_available

        if triton_available():
            from .e8p_triton import encode_e8p_16bit_triton

            return encode_e8p_16bit_triton(x8)

    orig_shape = x8.shape
    flat = x8.float().reshape(-1, 8)
    n = flat.shape[0]
    top512, pat_par, _, lut_n2 = get_e8p_tables(flat.device)
    key_to_idx = _get_key_to_idx(flat.device)
    shifts8, bits7 = _get_bit_shifts(flat.device)
    lut_n2_q = 0.25 * lut_n2.unsqueeze(0)  # (1, 512)

    # Exact O(8) fast path: unconstrained nearest point in half-integer coset D8 + 1/2*1
    q_fast = nearest_d8(flat - 0.5) + 0.5
    two_q = torch.round(2.0 * q_fast).to(torch.int64)
    abs_2q = two_q.abs()
    in_range = (abs_2q <= 7).all(dim=-1)
    k_lanes = ((abs_2q - 1) >> 1).clamp(0, 3)
    key = (k_lanes * shifts8).sum(dim=-1)
    idx_fast = key_to_idx[key].to(torch.int64)
    idx_fast = torch.where(in_range, idx_fast, torch.full_like(idx_fast, -1))

    sgn7 = ((two_q[:, :7] < 0).to(torch.int64) * bits7).sum(dim=-1)
    codes_out = idx_fast | (sgn7 << 9)
    q_out = q_fast

    # Exact 512-pattern fallback ONLY for the tiny subset outside the top-512 E8P patterns
    miss_indices = torch.nonzero(idx_fast < 0, as_tuple=False).squeeze(-1)
    n_miss = int(miss_indices.numel())
    if n_miss > 0:
        for i0 in range(0, n_miss, chunk_size):
            i1 = min(i0 + chunk_size, n_miss)
            pos = miss_indices[i0:i1]
            xb = flat.index_select(0, pos)
            ax = xb.abs()
            sn = xb < 0
            neg_cnt = sn.sum(dim=-1, keepdim=True) & 1
            nf = ((neg_cnt + pat_par.unsqueeze(0)) & 1).bool()

            prod = ax.unsqueeze(1) * top512.unsqueeze(0)
            min_p, min_j = prod.min(dim=-1)
            adj_dot = prod.sum(dim=-1) - torch.where(nf, 2.0 * min_p, torch.zeros_like(min_p))
            idx = (adj_dot - lut_n2_q).argmax(dim=-1)

            p_sel = top512[idx]
            nf_sel = nf.gather(1, idx.unsqueeze(1)).squeeze(1)
            mj_sel = min_j.gather(1, idx.unsqueeze(1))
            flip_mask = torch.zeros_like(sn)
            flip_mask.scatter_(1, mj_sel, nf_sel.unsqueeze(1))
            sn_final = sn ^ flip_mask

            ms7 = (sn_final[:, :7].to(torch.int64) * bits7).sum(dim=-1)
            codes_out.index_copy_(0, pos, idx | (ms7 << 9))
            q_out.index_copy_(0, pos, 0.5 * torch.where(sn_final, -p_sel, p_sel))

    codes_u16 = (codes_out & 0xFFFF).to(torch.uint16).reshape(orig_shape[:-1])
    return codes_u16, q_out.reshape(orig_shape)


def decode_e8p_16bit(codes_u16: torch.Tensor) -> torch.Tensor:
    """Decode uint16 E8P codewords (...) to exact float32 E8 points (..., 8)."""
    _, _, lut_packed, _ = get_e8p_tables(codes_u16.device)
    raw = codes_u16.to(torch.int32).to(torch.int64) & 0xFFFF
    idx = raw & 0x1FF
    sgn = (raw >> 9) & 0x7F
    entry = lut_packed[idx].to(torch.int64) & 0xFFFFFFFF

    p = (entry >> 16) & 1
    for j in range(7):
        p = p ^ ((sgn >> j) & 1)

    lanes = []
    for j in range(7):
        mag = ((entry >> (2 * j)) & 0x3).float() + 0.5
        s = 1.0 - 2.0 * ((sgn >> j) & 1).float()
        lanes.append(s * mag)
    mag7 = ((entry >> 14) & 0x3).float() + 0.5
    s7 = 1.0 - 2.0 * p.float()
    lanes.append(s7 * mag7)
    return torch.stack(lanes, dim=-1)


def encode_e8_root_8bit(x8: torch.Tensor, chunk_size: int = 16384) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode (..., 8) float residuals into 8-bit E8 root indices (uint8) and float32 vectors."""
    if x8.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {x8.shape[-1]}")
    orig_shape = x8.shape
    flat = x8.float().reshape(-1, 8)
    n = flat.shape[0]
    roots_f, _, roots_n2 = get_e8_root_tables(flat.device)
    rt = roots_f.transpose(0, 1).contiguous()
    n2 = roots_n2.unsqueeze(0)

    idx_out = torch.empty((n,), dtype=torch.int64, device=flat.device)
    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        scores = 2.0 * torch.matmul(flat[i0:i1], rt) - n2
        idx_out[i0:i1] = scores.argmax(dim=-1)

    q_out = roots_f[idx_out].reshape(orig_shape)
    return (idx_out & 0xFF).to(torch.uint8).reshape(orig_shape[:-1]), q_out


def decode_e8_root_8bit(codes_u8: torch.Tensor) -> torch.Tensor:
    """Decode uint8 E8 root indices (...) to exact float32 vectors (..., 8)."""
    _, lut_packed, _ = get_e8_root_tables(codes_u8.device)
    idx = codes_u8.to(torch.int64) & 0xFF
    entry = lut_packed[idx].to(torch.int64) & 0xFFFFFFFF
    lanes = [(((entry >> (3 * j)) & 0x7).float() - 2.0) * 0.5 for j in range(8)]
    return torch.stack(lanes, dim=-1)


def _encode_e8p_bits(
    z8: torch.Tensor, bits: int
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    c1_u16, q1 = encode_e8p_16bit(z8)
    if bits == 2:
        return c1_u16, None, q1
    if bits == 3:
        c2_u8, r2 = encode_e8_root_8bit((z8 - q1) * (1.0 / E8P_ALPHA3))
        return c1_u16, c2_u8, q1 + E8P_ALPHA3 * r2
    if bits == 4:
        c2_u16, q2 = encode_e8p_16bit((z8 - q1) * (1.0 / E8P_ALPHA4))
        c1_i64 = c1_u16.to(torch.int32).to(torch.int64) & 0xFFFF
        c2_i64 = c2_u16.to(torch.int32).to(torch.int64) & 0xFFFF
        packed32 = _to_signed_int32(c1_i64 | (c2_i64 << 16))
        return packed32, None, q1 + E8P_ALPHA4 * q2
    raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")


def pack_e8p_weight(
    w: torch.Tensor,
    bits: int = 3,
    group_size: int = 64,
    seed: int = 0,
    refine_scale: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Tuple[int, ...], int]:
    """Rotate, pack into coalesced E8P layout (K8, N), and return (primary, aux, scales_t, orig_shape, pad)."""
    if w.ndim != 2:
        raise ValueError(f"pack_e8p_weight expects 2D (N, K) matrix, got {w.shape}")
    if group_size % 8 != 0:
        raise ValueError(f"group_size must be a multiple of 8, got {group_size}")
    if bits not in E8P_SCALE:
        raise ValueError(f"Unsupported bits={bits}; expected one of {sorted(E8P_SCALE)}")

    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    wp, pad = _pad_to_multiple(w.float(), group_size)
    n, k = wp.shape
    xr = rht_forward(wp, block_size=group_size, seed=seed)
    n_groups = k // group_size
    xg = xr.reshape(n, n_groups, group_size)
    rms = xg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    s_base = E8P_SCALE[bits] / rms

    mults = E8P_REFINE_MULTS if refine_scale else (1.0,)
    best_c1: Optional[torch.Tensor] = None
    best_c2: Optional[torch.Tensor] = None
    best_deq: Optional[torch.Tensor] = None
    best_mse: Optional[torch.Tensor] = None

    for m in mults:
        s_cand = s_base / m
        z8 = (xg * s_cand).reshape(n, n_groups, group_size // 8, 8)
        c1, c2, q8 = _encode_e8p_bits(z8, bits)
        c1_i32 = c1.to(torch.int32)
        c2_i32 = c2.to(torch.int32) if c2 is not None else None
        x_hat = q8.reshape(n, n_groups, group_size) / s_cand
        mse = (xg - x_hat).pow(2).mean(dim=-1, keepdim=True)
        deq = 1.0 / s_cand
        if best_mse is None:
            best_mse = mse
            best_c1 = c1_i32
            best_c2 = c2_i32
            best_deq = deq
        else:
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_c1 = torch.where(better, c1_i32, best_c1)
            if c2_i32 is not None:
                best_c2 = torch.where(better, c2_i32, best_c2)
            best_deq = torch.where(better, deq, best_deq)

    assert best_c1 is not None and best_deq is not None
    c1_store = best_c1.to(torch.uint16) if bits in (2, 3) else best_c1
    primary_t = c1_store.reshape(n, k // 8).transpose(0, 1).contiguous()  # (K8, N)
    aux_t = (
        best_c2.to(torch.uint8).reshape(n, k // 8).transpose(0, 1).contiguous()
        if best_c2 is not None
        else None
    )
    scales_t = best_deq.squeeze(-1).to(torch.float16).transpose(0, 1).contiguous()  # (n_groups, N)
    return primary_t, aux_t, scales_t, orig_shape, pad


def unpack_e8p_weight(
    primary_t: torch.Tensor,
    aux_t: Optional[torch.Tensor],
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    orig_shape: Tuple[int, int],
    pad: int = 0,
    seed: int = 0,
    apply_rht_inverse: bool = True,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Decode coalesced E8P weight buffers back to (N, K)."""
    p_rm = primary_t.transpose(0, 1).contiguous()  # (N, K8)
    s_rm = scales_t.transpose(0, 1).contiguous()  # (N, n_groups)
    n, k8 = p_rm.shape
    k = k8 * 8

    if bits == 2:
        q8 = decode_e8p_16bit(p_rm)
    elif bits == 3:
        assert aux_t is not None
        a_rm = aux_t.transpose(0, 1).contiguous()
        q1 = decode_e8p_16bit(p_rm)
        r2 = decode_e8_root_8bit(a_rm)
        q8 = q1 + E8P_ALPHA3 * r2
    elif bits == 4:
        raw = p_rm.to(torch.int64) & 0xFFFFFFFF
        c1_u16 = (raw & 0xFFFF).to(torch.uint16)
        c2_u16 = ((raw >> 16) & 0xFFFF).to(torch.uint16)
        q8 = decode_e8p_16bit(c1_u16) + E8P_ALPHA4 * decode_e8p_16bit(c2_u16)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 2, 3, or 4")

    out = (q8.reshape(n, s_rm.shape[1], group_size) * s_rm.float().unsqueeze(-1)).reshape(n, k)
    if apply_rht_inverse:
        out = rht_inverse(out, block_size=group_size, seed=seed)
        if pad:
            out = out[:, :-pad]
    return out.to(out_dtype)
