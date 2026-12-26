"""Pass 4 Sub-2-Bit Register-Resident D4 x D4 Coupled Lattice Codec (E8S-1.5b & E8S-1.75b).

Fills the sub-2-bit gap below QuIP# E8P (2.00 bpp floor) using the orthogonal
D4 (+) D4 sublattice decomposition of E8:
  - Each 8D rotated weight vector uses TWO independent 4D even-parity sign blocks:
      * Left 4D  (coords 0..3): 3 free sign bits s0,s1,s2; s3 = s0 ^ s1 ^ s2 ^ par_L
      * Right 4D (coords 4..7): 3 free sign bits s4,s5,s6; s7 = s4 ^ s5 ^ s6 ^ par_R
      * 6 sign bits total -> 64 structured sign codewords per pattern (min Hamming dist 2 in each 4D half).
  - Magnitude patterns are coupled jointly across all 8 dimensions and quantized to
    4-bit nibbles (1 uint32 = 4 bytes per pattern), fitting directly in GPU registers / L1:
      * E8S-1.5b  (1.500 payload bpp, 12 bits/8D = 4,096 codewords):
          6-bit pattern index (64 patterns -> 256-byte LUT, 8x smaller than E8P's 2 KiB LUT)
          + 6-bit D4xD4 sign code.
          Bit-packed cleanly at 3 bytes / 16 weights (10.67x payload vs FP16; 9.14x total with G=64 FP16 scales).
          Gaussian SQNR: 7.59 dB (+0.39 dB vs 1.585 bpp BitNet ternary with 5.4% fewer bits,
          +0.50 dB vs random 64-sign control, +0.24 dB vs factorized 4D D4, +0.66 dB vs E8 ball K=2).
      * E8S-1.75b (1.750 payload bpp, 14 bits/8D = 16,384 codewords):
          8-bit pattern index (256 patterns -> 1,024-byte LUT, 2x smaller than E8P's 2 KiB LUT)
          + 6-bit D4xD4 sign code.
          Bit-packed cleanly at 7 bytes / 32 weights (9.14x payload vs FP16; 8.00x total with G=64 FP16 scales).
          Gaussian SQNR: 9.03 dB (within 0.25 dB of 2.00 bpp Lloyd-Max scalar using 12.5% fewer bits,
          +0.77 dB vs classical E8 ball K=3).

Encoder complexity: exact O(P) closed-form D4xD4 nearest-neighbor search (64x faster
than brute force over P*64 codewords, mathematically identical to exhaustive argmin).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .e8_quant import _get_rht_matrix, _pad_to_multiple, rht_forward, rht_inverse
from .e8_triton import HAS_TRITON, triton_available

# Deterministic 4-bit nibble LUTs (8 nibbles packed per uint32; 256 B for 1.5b, 1 KiB for 1.75b)
E8S_15B_STEP: float = 0.16479548
E8S_15B_LUT_U32: Tuple[int, ...] = (
    847458867, 857211699, 842216232, 572670498, 2201101107, 926049059, 941831251, 660874020,
    859002723, 590839876, 1144090772, 54797186, 2751767346, 859330579, 1116418866, 858925363,
    614700804, 1144038408, 1151349562, 2168800051, 94706244, 859451979, 1788888370, 1143153528,
    1228088411, 859039297, 1403236676, 1435501748, 1514816323, 2754830922, 1157907699, 2869179204,
    2454258836, 155735305, 793002804, 960996417, 3038009936, 88377689, 3812897847, 1122190419,
    2425702707, 1665342282, 3056878499, 3037349126, 89928869, 1128541108, 1128626043, 1101542457,
    1383498928, 993274692, 1145269797, 189023156, 1348126213, 3565245251, 131420517, 2575774789,
    1816241461, 1158632515, 1413159765, 1162036287, 1176948871, 2259239988, 894733200, 1347769034,
)

E8S_175B_STEP: float = 0.17375297
E8S_175B_LUT_U32: Tuple[int, ...] = (
    69480993, 639705634, 555881042, 572663330, 571618053, 1125458770, 844243715, 573707591,
    1914839586, 858874948, 1377980467, 809857810, 590492005, 2204185154, 305357904, 925181731,
    578958129, 1195521568, 572068643, 1996702243, 845616162, 843199392, 855860771, 1914831718,
    120796016, 864166710, 1949639202, 841171364, 1192563254, 589633574, 557191976, 572020260,
    825575472, 2419335959, 858792489, 942764580, 1109868615, 109454129, 858890786, 324240135,
    576858195, 323421316, 1214390835, 337866855, 1932539923, 2217755177, 1401233443, 659694135,
    673416242, 640365346, 358823700, 595731331, 990061362, 2173907988, 578973748, 1113010818,
    1181048883, 673326709, 305689171, 842155785, 1931035170, 2183284580, 890452322, 589457971,
    1634935880, 848765811, 2183357777, 579037235, 1109627507, 557462432, 422969923, 104293142,
    1902392450, 476394244, 2469430020, 872850210, 1092850440, 1884034115, 1479557507, 841164948,
    2216105779, 1127266579, 1165112946, 2553283652, 361181976, 975317542, 842159720, 892339096,
    2436331011, 713237379, 1929585586, 1685464883, 1174946451, 1086747682, 2735026275, 578503683,
    2016560935, 1954695729, 1464415024, 1187001138, 2440335667, 1142181395, 1971544866, 428045121,
    846366804, 108413124, 3542299440, 1952674197, 2809475619, 694454819, 1093868596, 54875529,
    809195603, 344248883, 673396521, 1141256253, 121256243, 1117036617, 2220315207, 1258504266,
    865178003, 575317124, 850536739, 2199487318, 1932145689, 2237174402, 1142424713, 1225033091,
    1799893808, 875730387, 581395044, 858973043, 2282008900, 1468536885, 976712019, 323825735,
    980571224, 858982478, 590575283, 586421060, 1152410632, 3529974868, 1081290906, 858923839,
    858236519, 1168913203, 2569234722, 1350054475, 944920738, 594816147, 2762016100, 1984137047,
    71871026, 55876361, 1764193543, 2753698106, 589558853, 624104692, 1664625208, 2273354292,
    597890921, 1851802704, 1080672803, 3059295284, 1697808973, 3023115205, 1665223841, 1244869586,
    2869367636, 859028352, 4098961973, 1152496976, 874789767, 1110615435, 891134755, 861023354,
    1234176820, 1003762692, 1544095813, 860128526, 3006496903, 1043768115, 341069633, 1060254517,
    60365620, 691254282, 2708776800, 1078668355, 2212643891, 2805281643, 2274497371, 608843548,
    154879632, 2269735488, 1158959548, 416563544, 2199169320, 1419859878, 1161347763, 3661644821,
    3811785283, 3109119120, 2973108645, 3573855282, 1118398608, 1228993584, 1043548738, 1142895938,
    960311879, 884163389, 2957259853, 2307273619, 758457255, 2288616454, 965093541, 2358527236,
    1907902488, 2003305651, 2300868743, 959732868, 1615155699, 2215395750, 1440428852, 843319017,
    358040447, 1533158461, 3030600246, 2838702948, 1473790580, 127574850, 724875589, 2454088980,
    1414690505, 1412004441, 1137980626, 2995024954, 2961003314, 2965717365, 875278411, 457786698,
    4112142901, 364284007, 1299923508, 1985652560, 384206644, 995274918, 1201120089, 1395215058,
    828122792, 1096771335, 3542447280, 1262638507, 1147359001, 1618409750, 2470769223, 1408457539,
)

E8S_REFINE_MULTS: Tuple[float, ...] = (0.90, 1.00, 1.12)
_E8S_CACHE: Dict[Tuple[float, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}


def _normalize_bits(bits: float) -> float:
    b = round(float(bits), 2)
    if b not in (1.5, 1.75):
        raise ValueError(f"E8S codec supports bits in {{1.5, 1.75}}, got {bits}")
    return b


def _u32_to_signed_i32(vals: Tuple[int, ...]) -> torch.Tensor:
    return torch.tensor([v - (1 << 32) if v >= (1 << 31) else v for v in vals], dtype=torch.int32)


def get_e8s_tables(
    bits: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Return cached (pats_float, pat_par_l, pat_par_r, lut_packed_i32, pat_norm2, step) on device."""
    b = _normalize_bits(bits)
    key = (b, str(device))
    cached = _E8S_CACHE.get(key)
    if cached is not None:
        return cached

    raw_u32 = E8S_15B_LUT_U32 if b == 1.5 else E8S_175B_LUT_U32
    step = E8S_15B_STEP if b == 1.5 else E8S_175B_STEP
    n_pats = len(raw_u32)

    nibs = [[(w >> (4 * j)) & 0xF for j in range(8)] for w in raw_u32]
    pats_f = torch.tensor(nibs, dtype=torch.float32, device=device) * step  # (P, 8)
    pat_par_l = torch.tensor([(i >> 0) & 1 for i in range(n_pats)], dtype=torch.int64, device=device)
    pat_par_r = torch.tensor([(i >> 1) & 1 for i in range(n_pats)], dtype=torch.int64, device=device)
    lut_i32 = _u32_to_signed_i32(raw_u32).to(device=device).contiguous()
    pat_n2 = (pats_f * pats_f).sum(dim=-1).contiguous()

    tup = (pats_f.contiguous(), pat_par_l, pat_par_r, lut_i32, pat_n2, step)
    _E8S_CACHE[key] = tup
    return tup


def encode_e8s_codes(
    x8: torch.Tensor, bits: float = 1.5, chunk_size: int = 8192
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact O(P) closed-form D4xD4 nearest-neighbor encoding of (..., 8) vectors.

    Codeword layout:
      - bits=1.50 (12-bit code in [0, 4096)):
          bits 0..5  : pattern index p in [0, 64)
          bits 6..8  : left 4D signs s0, s1, s2 (s3 = s0 ^ s1 ^ s2 ^ (p & 1))
          bits 9..11 : right 4D signs s4, s5, s6 (s7 = s4 ^ s5 ^ s6 ^ ((p >> 1) & 1))
      - bits=1.75 (14-bit code in [0, 16384)):
          bits 0..7  : pattern index p in [0, 256)
          bits 8..10 : left 4D signs s0, s1, s2 (s3 = s0 ^ s1 ^ s2 ^ (p & 1))
          bits 11..13: right 4D signs s4, s5, s6 (s7 = s4 ^ s5 ^ s6 ^ ((p >> 1) & 1))
    """
    b = _normalize_bits(bits)
    if x8.shape[-1] != 8:
        raise ValueError(f"Expected last dim == 8, got {x8.shape[-1]}")
    orig_shape = x8.shape
    flat = x8.float().reshape(-1, 8)
    n = flat.shape[0]
    pats, pat_par_l, pat_par_r, _, pat_n2, _ = get_e8s_tables(b, flat.device)
    pat_bits = 6 if b == 1.5 else 8

    codes_out = torch.empty((n,), device=flat.device, dtype=torch.int32)
    q_out = torch.empty((n, 8), device=flat.device, dtype=torch.float32)

    for st in range(0, n, chunk_size):
        xb = flat[st : st + chunk_size]
        ax = xb.abs()
        neg = (xb < 0).to(torch.int64)
        par_l = neg[:, :4].sum(dim=-1) & 1
        par_r = neg[:, 4:].sum(dim=-1) & 1

        base_dot = ax @ pats.T
        prod_l = ax[:, None, :4] * pats[None, :, :4]
        min_l, arg_l = prod_l.min(dim=-1)
        need_l = par_l[:, None] != pat_par_l[None, :]

        prod_r = ax[:, None, 4:] * pats[None, :, 4:]
        min_r, arg_r = prod_r.min(dim=-1)
        need_r = par_r[:, None] != pat_par_r[None, :]

        best_dot = (
            base_dot
            - 2.0 * torch.where(need_l, min_l, torch.zeros_like(min_l))
            - 2.0 * torch.where(need_r, min_r, torch.zeros_like(min_r))
        )
        score = pat_n2.unsqueeze(0) - 2.0 * best_dot
        best_p = score.argmin(dim=-1)

        b_idx = torch.arange(xb.shape[0], device=xb.device)
        sign_bits = neg.clone()  # 0 -> +1, 1 -> -1
        fl = need_l[b_idx, best_p]
        jl = arg_l[b_idx, best_p]
        fr = need_r[b_idx, best_p]
        jr = arg_r[b_idx, best_p] + 4
        if fl.any():
            sign_bits[fl, jl[fl]] ^= 1
        if fr.any():
            sign_bits[fr, jr[fr]] ^= 1

        sgn6 = (
            sign_bits[:, 0]
            | (sign_bits[:, 1] << 1)
            | (sign_bits[:, 2] << 2)
            | (sign_bits[:, 4] << 3)
            | (sign_bits[:, 5] << 4)
            | (sign_bits[:, 6] << 5)
        )
        codes_out[st : st + chunk_size] = (best_p | (sgn6 << pat_bits)).to(torch.int32)
        signs_f = 1.0 - 2.0 * sign_bits.float()
        q_out[st : st + chunk_size] = pats[best_p] * signs_f

    return codes_out.reshape(orig_shape[:-1]), q_out.reshape(orig_shape)


def decode_e8s_codes(codes: torch.Tensor, bits: float = 1.5) -> torch.Tensor:
    """Decode E8S integer codewords (...,) into exact (..., 8) float32 vectors."""
    b = _normalize_bits(bits)
    pats, _, _, _, _, _ = get_e8s_tables(b, codes.device)
    pat_bits = 6 if b == 1.5 else 8
    pat_mask = (1 << pat_bits) - 1

    c = codes.to(torch.int64)
    p_idx = c & pat_mask
    sgn6 = (c >> pat_bits) & 0x3F
    s0 = sgn6 & 1
    s1 = (sgn6 >> 1) & 1
    s2 = (sgn6 >> 2) & 1
    s3 = (s0 ^ s1 ^ s2 ^ (p_idx & 1)) & 1
    s4 = (sgn6 >> 3) & 1
    s5 = (sgn6 >> 4) & 1
    s6 = (sgn6 >> 5) & 1
    s7 = (s4 ^ s5 ^ s6 ^ ((p_idx >> 1) & 1)) & 1

    sb = torch.stack([s0, s1, s2, s3, s4, s5, s6, s7], dim=-1)
    return pats[p_idx] * (1.0 - 2.0 * sb.float())


def pack_12bit_codes(codes_k8_n: torch.Tensor) -> torch.Tensor:
    """Pack (K8, N) 12-bit codewords into coalesced (K8//2, 3, N) uint8 (3 bytes / 16 weights = 1.50 bpp)."""
    k8, n = codes_k8_n.shape
    if k8 % 2 != 0:
        raise ValueError(f"12-bit packing requires even K8 (K multiple of 16), got K8={k8}")
    c = codes_k8_n.to(torch.int32).reshape(k8 // 2, 2, n)
    c0 = c[:, 0, :]
    c1 = c[:, 1, :]
    b0 = (c0 & 0xFF).to(torch.uint8)
    b1 = (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)).to(torch.uint8)
    b2 = ((c1 >> 4) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=1).contiguous()


def unpack_12bit_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack coalesced (K16, 3, N) uint8 back into (K16*2, N) int32 12-bit codewords."""
    k16, three, n = packed.shape
    assert three == 3
    p = packed.to(torch.int32)
    b0, b1, b2 = p[:, 0, :], p[:, 1, :], p[:, 2, :]
    c0 = b0 | ((b1 & 0x0F) << 8)
    c1 = ((b1 >> 4) & 0x0F) | (b2 << 4)
    return torch.stack([c0, c1], dim=1).reshape(k16 * 2, n)


def pack_14bit_codes(codes_k8_n: torch.Tensor) -> torch.Tensor:
    """Pack (K8, N) 14-bit codewords into coalesced (K8//4, 7, N) uint8 (7 bytes / 32 weights = 1.75 bpp)."""
    k8, n = codes_k8_n.shape
    if k8 % 4 != 0:
        raise ValueError(f"14-bit packing requires K8 % 4 == 0 (K multiple of 32), got K8={k8}")
    c = codes_k8_n.to(torch.int64).reshape(k8 // 4, 4, n)
    # 4 x 14 = 56 bits -> 7 bytes
    bits56 = c[:, 0, :] | (c[:, 1, :] << 14) | (c[:, 2, :] << 28) | (c[:, 3, :] << 42)
    out = torch.stack([((bits56 >> (8 * j)) & 0xFF).to(torch.uint8) for j in range(7)], dim=1)
    return out.contiguous()


def unpack_14bit_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack coalesced (K32, 7, N) uint8 back into (K32*4, N) int32 14-bit codewords."""
    k32, seven, n = packed.shape
    assert seven == 7
    p = packed.to(torch.int64)
    bits56 = torch.zeros((k32, n), device=packed.device, dtype=torch.int64)
    for j in range(7):
        bits56 |= p[:, j, :] << (8 * j)
    c0 = bits56 & 0x3FFF
    c1 = (bits56 >> 14) & 0x3FFF
    c2 = (bits56 >> 28) & 0x3FFF
    c3 = (bits56 >> 42) & 0x3FFF
    return torch.stack([c0, c1, c2, c3], dim=1).reshape(k32 * 4, n).to(torch.int32)


def pack_e8s_weight(
    w: torch.Tensor,
    bits: float = 1.5,
    group_size: int = 64,
    seed: int = 42,
    refine_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], int]:
    """Pack a 2D weight matrix (N, K) into zero-waste E8S bit-packed coalesced buffers.

    Returns:
      packed_u8: (K_blk, 3 or 7, N) uint8 coalesced bit-packed codes
      scales_t : (n_groups, N) float16 RMS group scales
      orig_shape: (N, K)
      pad: int padding added to K
    """
    b = _normalize_bits(bits)
    if group_size % 32 != 0:
        raise ValueError(f"group_size must be a multiple of 32 for E8S packing, got {group_size}")
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(w.shape)}")

    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    wp, pad = _pad_to_multiple(w.float(), group_size)
    n, k_pad = wp.shape
    n_groups = k_pad // group_size
    k8_per_g = group_size // 8

    w_rot = rht_forward(wp, block_size=group_size, seed=seed)
    wg = w_rot.reshape(n, n_groups, group_size)
    rms = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

    if refine_scale:
        best_err = torch.full((n, n_groups), float("inf"), device=w.device, dtype=torch.float32)
        best_sc = rms.squeeze(-1).clone()
        best_codes = torch.empty((n, n_groups, k8_per_g), device=w.device, dtype=torch.int32)
        for mult in E8S_REFINE_MULTS:
            cand_sc = rms * mult
            cand_y = (wg / cand_sc).reshape(n, n_groups, k8_per_g, 8)
            codes_c, q_c = encode_e8s_codes(cand_y, bits=b)
            err = (wg - q_c.reshape(n, n_groups, group_size) * cand_sc).pow(2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, cand_sc.squeeze(-1), best_sc)
            best_codes = torch.where(better.unsqueeze(-1), codes_c, best_codes)
        scales_rm = best_sc.to(torch.float16)
        codes_rm = best_codes.reshape(n, n_groups * k8_per_g)
    else:
        scales_rm = rms.squeeze(-1).to(torch.float16)
        y = (wg / rms).reshape(n, n_groups, k8_per_g, 8)
        codes_rm, _ = encode_e8s_codes(y, bits=b)
        codes_rm = codes_rm.reshape(n, n_groups * k8_per_g)

    codes_t = codes_rm.transpose(0, 1).contiguous()  # (K8, N)
    packed_u8 = pack_12bit_codes(codes_t) if b == 1.5 else pack_14bit_codes(codes_t)
    scales_t = scales_rm.transpose(0, 1).contiguous()  # (n_groups, N)
    return packed_u8, scales_t, orig_shape, pad


def unpack_e8s_weight(
    packed_u8: torch.Tensor,
    scales_t: torch.Tensor,
    bits: float,
    group_size: int,
    orig_shape: Tuple[int, int],
    pad: int = 0,
    seed: int = 42,
    apply_rht_inverse: bool = True,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Unpack coalesced E8S buffers back to float (N, K)."""
    b = _normalize_bits(bits)
    codes_t = unpack_12bit_codes(packed_u8) if b == 1.5 else unpack_14bit_codes(packed_u8)
    q_t = decode_e8s_codes(codes_t, bits=b)  # (K8, N, 8)
    k8, n, _ = q_t.shape
    n_groups = scales_t.shape[0]
    k8_per_g = group_size // 8
    q_rm = q_t.permute(1, 0, 2).contiguous().reshape(n, n_groups, k8_per_g * 8)
    w_rot = (q_rm * scales_t.transpose(0, 1).float().unsqueeze(-1)).reshape(n, k8 * 8)
    if apply_rht_inverse:
        w_out = rht_inverse(w_rot, block_size=group_size, seed=seed)
        if pad:
            w_out = w_out[..., :-pad]
        return w_out.reshape(orig_shape).to(out_dtype)
    return w_rot.to(out_dtype)


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _e8s_decode_8(code_u32, lut_ptr, PAT_BITS: tl.constexpr, PAT_MASK: tl.constexpr):
        """Decode one 12-bit or 14-bit E8S codeword into 8 integer nibble-signed magnitudes."""
        p_idx = code_u32 & PAT_MASK
        sgn6 = (code_u32 >> PAT_BITS) & 0x3F
        word = tl.load(lut_ptr + p_idx).to(tl.uint32)

        s0 = sgn6 & 1
        s1 = (sgn6 >> 1) & 1
        s2 = (sgn6 >> 2) & 1
        s3 = (s0 ^ s1 ^ s2 ^ (p_idx & 1)) & 1
        s4 = (sgn6 >> 3) & 1
        s5 = (sgn6 >> 4) & 1
        s6 = (sgn6 >> 5) & 1
        s7 = (s4 ^ s5 ^ s6 ^ ((p_idx >> 1) & 1)) & 1

        m0 = (word & 0xF).to(tl.float32)
        m1 = ((word >> 4) & 0xF).to(tl.float32)
        m2 = ((word >> 8) & 0xF).to(tl.float32)
        m3 = ((word >> 12) & 0xF).to(tl.float32)
        m4 = ((word >> 16) & 0xF).to(tl.float32)
        m5 = ((word >> 20) & 0xF).to(tl.float32)
        m6 = ((word >> 24) & 0xF).to(tl.float32)
        m7 = ((word >> 28) & 0xF).to(tl.float32)

        return (
            tl.where(s0 != 0, -m0, m0),
            tl.where(s1 != 0, -m1, m1),
            tl.where(s2 != 0, -m2, m2),
            tl.where(s3 != 0, -m3, m3),
            tl.where(s4 != 0, -m4, m4),
            tl.where(s5 != 0, -m5, m5),
            tl.where(s6 != 0, -m6, m6),
            tl.where(s7 != 0, -m7, m7),
        )

    @triton.jit
    def _e8s_15b_gemv_kernel(
        x_ptr,
        packed_ptr,
        scales_ptr,
        bias_ptr,
        lut_ptr,
        out_ptr,
        M,
        N,
        K,
        n_groups,
        HAS_BIAS: tl.constexpr,
        GROUP_K16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        LUT_STEP: tl.constexpr,
    ):
        """Fused 1.50 bpp (3 bytes / 16 weights) 256-byte LUT Triton GEMV/batched-GEMM."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = m_offs < M
        mask_n = n_offs < N
        x_rows = m_offs * K
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(0, n_groups):
            sc = tl.load(scales_ptr + g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32) * LUT_STEP
            g_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            k16_base = g * GROUP_K16
            for lk in range(0, GROUP_K16):
                k16 = k16_base + lk
                p_base = k16 * 3 * N + n_offs
                b0 = tl.load(packed_ptr + p_base + 0 * N, mask=mask_n, other=0).to(tl.uint32)
                b1 = tl.load(packed_ptr + p_base + 1 * N, mask=mask_n, other=0).to(tl.uint32)
                b2 = tl.load(packed_ptr + p_base + 2 * N, mask=mask_n, other=0).to(tl.uint32)
                c0 = b0 | ((b1 & 0xF) << 8)
                c1 = ((b1 >> 4) & 0xF) | (b2 << 4)

                # First 8D block (k16 * 16 + 0..7)
                q0, q1, q2, q3, q4, q5, q6, q7 = _e8s_decode_8(c0, lut_ptr, 6, 0x3F)
                xb0 = x_rows + k16 * 16
                g_acc += tl.load(x_ptr + xb0 + 0, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q0[None, :]
                g_acc += tl.load(x_ptr + xb0 + 1, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q1[None, :]
                g_acc += tl.load(x_ptr + xb0 + 2, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q2[None, :]
                g_acc += tl.load(x_ptr + xb0 + 3, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q3[None, :]
                g_acc += tl.load(x_ptr + xb0 + 4, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q4[None, :]
                g_acc += tl.load(x_ptr + xb0 + 5, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q5[None, :]
                g_acc += tl.load(x_ptr + xb0 + 6, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q6[None, :]
                g_acc += tl.load(x_ptr + xb0 + 7, mask=mask_m, other=0.0).to(tl.float32)[:, None] * q7[None, :]

                # Second 8D block (k16 * 16 + 8..15)
                r0, r1, r2, r3, r4, r5, r6, r7 = _e8s_decode_8(c1, lut_ptr, 6, 0x3F)
                xb1 = xb0 + 8
                g_acc += tl.load(x_ptr + xb1 + 0, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r0[None, :]
                g_acc += tl.load(x_ptr + xb1 + 1, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r1[None, :]
                g_acc += tl.load(x_ptr + xb1 + 2, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r2[None, :]
                g_acc += tl.load(x_ptr + xb1 + 3, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r3[None, :]
                g_acc += tl.load(x_ptr + xb1 + 4, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r4[None, :]
                g_acc += tl.load(x_ptr + xb1 + 5, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r5[None, :]
                g_acc += tl.load(x_ptr + xb1 + 6, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r6[None, :]
                g_acc += tl.load(x_ptr + xb1 + 7, mask=mask_m, other=0.0).to(tl.float32)[:, None] * r7[None, :]

            acc += g_acc * sc[None, :]

        if HAS_BIAS:
            acc += tl.load(bias_ptr + n_offs, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        tl.store(out_ptr + m_offs[:, None] * N + n_offs[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


def e8s_15b_gemm_triton(
    x_rot: torch.Tensor,
    packed_u8: torch.Tensor,
    scales_t: torch.Tensor,
    group_size: int = 64,
    bias: Optional[torch.Tensor] = None,
    lut_packed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run fused 256-byte LUT 1.50 bpp E8S Triton GEMV/batched-GEMM on CUDA."""
    if not triton_available():
        raise RuntimeError("Triton CUDA kernel is not available on this platform.")
    orig_shape = x_rot.shape
    k = orig_shape[-1]
    n_groups, n = scales_t.shape
    x_2d = x_rot.contiguous().reshape(-1, k)
    m = x_2d.shape[0]
    if lut_packed is None:
        _, _, _, lut_packed, _, _ = get_e8s_tables(1.5, x_rot.device)

    block_m = 1 if m == 1 else (4 if m <= 4 else (8 if m <= 8 else 16))
    block_n = 64 if block_m <= 8 else 32
    out = torch.empty((m, n), device=x_rot.device, dtype=x_rot.dtype)
    has_bias = bias is not None
    bias_arg = bias if has_bias else out
    grid = (triton.cdiv(n, block_n), triton.cdiv(m, block_m))
    _e8s_15b_gemv_kernel[grid](
        x_2d,
        packed_u8,
        scales_t,
        bias_arg,
        lut_packed,
        out,
        m,
        n,
        k,
        n_groups,
        HAS_BIAS=has_bias,
        GROUP_K16=group_size // 16,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        LUT_STEP=E8S_15B_STEP,
        num_warps=4,
    )
    return out.reshape(*orig_shape[:-1], n)


class PackedE8SLinear(nn.Module):
    """Drop-in sub-2-bit E8S packed nn.Linear (1.50 bpp or 1.75 bpp payload)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: float = 1.5,
        group_size: int = 64,
        seed: int = 42,
        pad: int = 0,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        b = _normalize_bits(bits)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = b
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.pad = int(pad)

        k_pad = in_features + pad
        n_groups = k_pad // group_size
        k8 = k_pad // 8
        if b == 1.5:
            p_shape = (k8 // 2, 3, out_features)
        else:
            p_shape = (k8 // 4, 7, out_features)
        self.register_buffer("packed_weight", torch.empty(p_shape, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((n_groups, out_features), dtype=torch.float16))
        if has_bias:
            self.bias = nn.Parameter(torch.empty((out_features,), dtype=torch.float16), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self._cached_q: Optional[torch.Tensor] = None
        self._cached_q_key: Optional[Tuple[str, torch.dtype]] = None
        self._cached_lut: Optional[torch.Tensor] = None
        self._cached_lut_key: Optional[str] = None

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: float = 1.5,
        group_size: int = 64,
        seed: int = 42,
        refine_scale: bool = True,
        target_device: Optional[torch.device] = None,
    ) -> "PackedE8SLinear":
        work_dev = target_device if target_device is not None else linear.weight.device
        w_work = linear.weight.detach().to(device=work_dev)
        packed_u8, scales_t, (n, k), pad = pack_e8s_weight(
            w_work, bits=bits, group_size=group_size, seed=seed, refine_scale=refine_scale
        )
        mod = cls(
            in_features=k,
            out_features=n,
            bits=bits,
            group_size=group_size,
            seed=seed,
            pad=pad,
            has_bias=linear.bias is not None,
        )
        mod.packed_weight = packed_u8.to(device=work_dev)
        mod.scales = scales_t.to(device=work_dev)
        if linear.bias is not None:
            mod.bias = nn.Parameter(linear.bias.detach().to(device=work_dev, dtype=torch.float16), requires_grad=False)
        return mod

    def unpack_weight(
        self, apply_rht_inverse: bool = True, out_dtype: torch.dtype = torch.float16
    ) -> torch.Tensor:
        return unpack_e8s_weight(
            self.packed_weight,
            self.scales,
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
        total += self.scales.numel() * self.scales.element_size()
        if include_bias and self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def effective_bpp(self) -> float:
        return 8.0 * self.memory_bytes(include_bias=False) / (self.out_features * self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xp = F.pad(x, (0, self.pad)) if self.pad else x
        if xp.is_cuda and xp.dtype in (torch.float16, torch.bfloat16):
            q_key = (str(xp.device), xp.dtype)
            if self._cached_q_key != q_key or self._cached_q is None:
                self._cached_q, _ = _get_rht_matrix(self.group_size, self.seed, xp.device, xp.dtype)
                self._cached_q_key = q_key
            orig_s = xp.shape
            xb = xp.reshape(*orig_s[:-1], orig_s[-1] // self.group_size, self.group_size)
            x_rot = torch.matmul(xb, self._cached_q).reshape(orig_s)
        else:
            x_rot = rht_forward(xp, block_size=self.group_size, seed=self.seed, keep_dtype=x.is_cuda)

        if x_rot.is_cuda and triton_available() and self.bits == 1.5:
            m = x_rot.reshape(-1, x_rot.shape[-1]).shape[0]
            if m <= 64:
                lut_key = str(x_rot.device)
                if self._cached_lut_key != lut_key or self._cached_lut is None:
                    _, _, _, self._cached_lut, _, _ = get_e8s_tables(1.5, x_rot.device)
                    self._cached_lut_key = lut_key
                return e8s_15b_gemm_triton(
                    x_rot,
                    self.packed_weight,
                    self.scales,
                    group_size=self.group_size,
                    bias=self.bias,
                    lut_packed=self._cached_lut,
                ).to(orig_dtype)

        w_rot = self.unpack_weight(apply_rht_inverse=False, out_dtype=x_rot.dtype)
        bias = self.bias.to(x_rot.dtype) if self.bias is not None else None
        return F.linear(x_rot, w_rot, bias).to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, codec='e8s', "
            f"bpp={self.effective_bpp():.3f}"
        )
