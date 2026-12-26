"""Tests for Pass 4 sub-2-bit E8S (1.50 bpp & 1.75 bpp) D4xD4 coupled lattice codec."""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.quant import (
    PackedE8SLinear,
    decode_e8s_codes,
    encode_e8s_codes,
    pack_12bit_codes,
    pack_14bit_codes,
    pack_e8s_weight,
    triton_available,
    unpack_12bit_codes,
    unpack_14bit_codes,
    unpack_e8s_weight,
)
from dihedral_llm.quant.e8s_codec import e8s_15b_gemm_triton, get_e8s_tables


def _sqnr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = x.double().pow(2).mean().item()
    err = (x.double() - x_hat.double()).pow(2).mean().item()
    return 10.0 * math.log10(sig / max(err, 1e-18))


@pytest.mark.parametrize("bits,n_codes,lut_bytes", [(1.5, 4096, 256), (1.75, 16384, 1024)])
def test_e8s_codebook_size_lut_bytes_and_d4xd4_parity(bits, n_codes, lut_bytes):
    pats, par_l, par_r, lut_i32, _, _ = get_e8s_tables(bits, torch.device("cpu"))
    assert lut_i32.numel() * lut_i32.element_size() == lut_bytes
    codes = torch.arange(n_codes, dtype=torch.int32)
    pts = decode_e8s_codes(codes, bits=bits)
    assert pts.shape == (n_codes, 8)
    # Check exact D4xD4 parity on every codeword whose entries are nonzero
    pat_mask = 0x3F if bits == 1.5 else 0xFF
    p_idx = (codes & pat_mask).long()
    # Re-verify sign parity directly from codeword bits
    pat_bits = 6 if bits == 1.5 else 8
    sgn6 = (codes >> pat_bits) & 0x3F
    s0, s1, s2 = sgn6 & 1, (sgn6 >> 1) & 1, (sgn6 >> 2) & 1
    s3 = (s0 ^ s1 ^ s2 ^ (p_idx & 1)) & 1
    s4, s5, s6 = (sgn6 >> 3) & 1, (sgn6 >> 4) & 1, (sgn6 >> 5) & 1
    s7 = (s4 ^ s5 ^ s6 ^ ((p_idx >> 1) & 1)) & 1
    assert torch.equal((s0 + s1 + s2 + s3) & 1, par_l[p_idx])
    assert torch.equal((s4 + s5 + s6 + s7) & 1, par_r[p_idx])


@pytest.mark.parametrize("bits,n_codes", [(1.5, 4096), (1.75, 16384)])
def test_e8s_closed_form_encoder_matches_bruteforce_exact(bits, n_codes):
    """Verify O(P) closed-form D4xD4 encoder achieves exact brute-force argmin distance."""
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(128, 8, generator=g) * 1.3
    codes, q = encode_e8s_codes(x, bits=bits)
    q_dec = decode_e8s_codes(codes, bits=bits)
    assert torch.allclose(q, q_dec, atol=1e-6)

    # Compare distance against exhaustive brute-force over all n_codes codewords
    all_cb = decode_e8s_codes(torch.arange(n_codes, dtype=torch.int32), bits=bits)
    d2_enc = (x - q).pow(2).sum(dim=-1)
    d2_bf = (x.unsqueeze(1) - all_cb.unsqueeze(0)).pow(2).sum(dim=-1).min(dim=-1).values
    assert torch.allclose(d2_enc, d2_bf, atol=1e-4, rtol=1e-4)


def test_12bit_and_14bit_zero_waste_bitpacking_roundtrip():
    g = torch.Generator().manual_seed(77)
    c12 = torch.randint(0, 4096, (16, 37), generator=g, dtype=torch.int32)
    p12 = pack_12bit_codes(c12)
    assert p12.shape == (8, 3, 37) and p12.dtype == torch.uint8
    assert torch.equal(unpack_12bit_codes(p12), c12)

    c14 = torch.randint(0, 16384, (16, 37), generator=g, dtype=torch.int32)
    p14 = pack_14bit_codes(c14)
    assert p14.shape == (4, 7, 37) and p14.dtype == torch.uint8
    assert torch.equal(unpack_14bit_codes(p14), c14)


def test_e8s_beats_bitnet_ternary_and_scales_cleanly():
    """Note-17 gate: 1.50 bpp E8S (256 B LUT) must beat 1.585 bpp BitNet ternary with fewer bits."""
    g = torch.Generator().manual_seed(2026)
    x_gauss = torch.randn(1024, 64, generator=g)

    # BitNet 1.585 bpp optimal ternary scalar baseline per G=64 group
    rms = x_gauss.pow(2).mean(dim=-1, keepdim=True).sqrt()
    xn = x_gauss / rms
    q_tern = torch.where(xn.abs() < 0.612003, torch.zeros_like(xn), xn.sign() * 1.224006) * rms
    sqnr_tern = _sqnr_db(x_gauss, q_tern)

    p15, sc15, sh15, pad15 = pack_e8s_weight(x_gauss, bits=1.5, group_size=64, seed=7, refine_scale=False)
    xh15 = unpack_e8s_weight(p15, sc15, bits=1.5, group_size=64, orig_shape=sh15, pad=pad15, seed=7, out_dtype=torch.float32)
    sqnr_15 = _sqnr_db(x_gauss, xh15)
    assert sqnr_15 - sqnr_tern > 0.30, f"E8S-1.5b {sqnr_15:.3f} vs BitNet-1.585b {sqnr_tern:.3f}"

    p175, sc175, sh175, pad175 = pack_e8s_weight(x_gauss, bits=1.75, group_size=64, seed=7, refine_scale=False)
    xh175 = unpack_e8s_weight(p175, sc175, bits=1.75, group_size=64, orig_shape=sh175, pad=pad175, seed=7, out_dtype=torch.float32)
    sqnr_175 = _sqnr_db(x_gauss, xh175)
    assert sqnr_175 > 8.95, f"E8S-1.75b SQNR too low: {sqnr_175:.3f} dB"


@pytest.mark.parametrize("bits,expected_bpp", [(1.5, 1.75), (1.75, 2.0)])
def test_packed_e8s_linear_folding_and_bpp(bits, expected_bpp):
    torch.manual_seed(31)
    lin = nn.Linear(128, 64, bias=True).float()
    plin = PackedE8SLinear.from_linear(lin, bits=bits, group_size=64, seed=5, refine_scale=True)
    assert abs(plin.effective_bpp() - expected_bpp) < 1e-6

    w_unp = plin.unpack_weight(apply_rht_inverse=True, out_dtype=torch.float32)
    x = torch.randn(2, 5, 128, dtype=torch.float32)
    y_fold = plin(x)
    y_exp = F.linear(x, w_unp, plin.bias.float())
    assert torch.allclose(y_fold, y_exp, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not triton_available(), reason="Requires Triton + CUDA GPU")
def test_e8s_15b_triton_matches_pytorch_reference():
    torch.manual_seed(99)
    for n, k in ((128, 256), (4096, 512), (195, 256)):
        lin = nn.Linear(k, n, bias=True).cuda().half()
        plin = PackedE8SLinear.from_linear(lin, bits=1.5, group_size=64, seed=11, refine_scale=False)
        w_ref = plin.unpack_weight(apply_rht_inverse=False, out_dtype=torch.float16)
        for m in (1, 4, 16, 25):
            x_rot = torch.randn(m, k, device="cuda", dtype=torch.float16)
            y_ref = F.linear(x_rot, w_ref, plin.bias)
            y_tri = e8s_15b_gemm_triton(x_rot, plin.packed_weight, plin.scales, group_size=64, bias=plin.bias)
            assert torch.allclose(y_tri, y_ref, atol=6e-2, rtol=6e-2), (
                f"e8s_15b triton {n}x{k} m={m} max_diff={(y_tri - y_ref).abs().max().item()}"
            )
