"""Tests for real bit-packed Conway-Sloane E8 Voronoi codec and PackedE8Linear."""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.quant import (
    PackedE8Linear,
    decode_e8_voronoi_codes,
    encode_e8_voronoi_codes,
    pack_codes,
    pack_e8_tensor,
    pack_model_linear_weights,
    quantize_scalar_rtn,
    triton_available,
    unpack_codes,
    unpack_e8_tensor,
)
from dihedral_llm.quant.e8_packed import (
    E8_BASIS_INV,
    E8_OFFSET,
    transpose_pack_for_gpu,
    untranspose_pack_from_gpu,
)


def _sqnr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = x.double().pow(2).mean().item()
    err = (x.double() - x_hat.double()).pow(2).mean().item()
    return 10.0 * math.log10(sig / max(err, 1e-18))


def test_pack_unpack_codes_bit_exact_and_minimal_bytes():
    g = torch.Generator().manual_seed(42)
    for bits, expected_dtype, expected_bytes_per_block in [
        (2, torch.uint16, 2),
        (3, torch.uint8, 3),
        (4, torch.int32, 4),
    ]:
        codes = torch.randint(0, 1 << bits, (17, 13, 8), generator=g, dtype=torch.int64)
        packed = pack_codes(codes, bits)
        assert packed.dtype == expected_dtype
        bytes_per_block = (packed.numel() * packed.element_size()) / (17 * 13)
        assert bytes_per_block == expected_bytes_per_block
        unpacked = unpack_codes(packed, bits)
        assert torch.equal(codes, unpacked)


def test_voronoi_2bit_all_65536_codes_bijective():
    grid = torch.arange(4, dtype=torch.int64)
    all_z = torch.cartesian_prod(*([grid] * 8))
    assert all_z.shape == (65536, 8)
    decoded = decode_e8_voronoi_codes(all_z, bits=2)
    re_encoded = torch.remainder(
        torch.round(torch.matmul(decoded - E8_OFFSET, E8_BASIS_INV)).to(torch.int64),
        4,
    )
    assert torch.equal(all_z, re_encoded)


def test_encode_decode_voronoi_roundtrip_and_sqnr_gain():
    g = torch.Generator().manual_seed(2026)
    x_gauss = torch.randn(1024, 64, generator=g)

    z = torch.randn(1024, 64, generator=g)
    chi2 = torch.randn(1024, 64, 3, generator=g).pow(2).sum(dim=-1)
    x_heavy = z / torch.sqrt(chi2 / 3.0)
    x_heavy = x_heavy / x_heavy.std()

    min_gain = {2: 0.50, 3: 0.90, 4: 1.20}
    for name, x in (("gaussian", x_gauss), ("student_t3", x_heavy)):
        for b in (2, 3, 4):
            packed, scales, orig_shape, pad = pack_e8_tensor(
                x, bits=b, group_size=64, seed=7, refine_scale=False
            )
            x_hat = unpack_e8_tensor(
                packed, scales, bits=b, group_size=64, orig_shape=orig_shape,
                pad=pad, seed=7, apply_rht_inverse=True, out_dtype=torch.float32,
            )
            x_rs = quantize_scalar_rtn(x, bits=b, group_size=64, rotate=True, seed=7)
            sqnr_e8 = _sqnr_db(x, x_hat)
            sqnr_rs = _sqnr_db(x, x_rs)
            assert sqnr_e8 - sqnr_rs > min_gain[b], (
                f"{name} b={b}: packed E8 {sqnr_e8:.2f} vs rot_scalar {sqnr_rs:.2f}"
            )


def test_transpose_pack_gpu_roundtrip():
    g = torch.Generator().manual_seed(1234)
    for bits in (2, 3, 4):
        codes = torch.randint(0, 1 << bits, (131, 24, 8), generator=g, dtype=torch.int64)
        packed_rm = pack_codes(codes, bits)
        packed_t = transpose_pack_for_gpu(packed_rm, bits)
        assert packed_t.numel() * packed_t.element_size() == packed_rm.numel() * packed_rm.element_size()
        roundtrip = untranspose_pack_from_gpu(packed_t, bits)
        assert torch.equal(packed_rm, roundtrip)
        assert torch.equal(codes, unpack_codes(roundtrip, bits))


def test_packed_e8_linear_rht_folding_and_bpp():
    torch.manual_seed(11)
    for bits in (2, 3, 4):
        lin = nn.Linear(128, 64, bias=True).float()
        packed_lin = PackedE8Linear.from_linear(
            lin, bits=bits, group_size=64, seed=5, refine_scale=True, codec="voronoi"
        )
        expected_bpp = bits + 16.0 / 64.0  # payload bits + fp16 scale per 64 weights
        assert abs(packed_lin.effective_bpp() - expected_bpp) < 1e-6

        w_unpacked = packed_lin.unpack_weight(apply_rht_inverse=True, out_dtype=torch.float32)
        x = torch.randn(3, 5, 128, dtype=torch.float32)
        y_folded = packed_lin(x)
        y_explicit = F.linear(x, w_unpacked, packed_lin.bias.float())
        assert torch.allclose(y_folded, y_explicit, atol=1e-3, rtol=1e-3)


def test_pack_model_linear_weights_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    stats = pack_model_linear_weights(model, bits=3, group_size=64, refine_scale=True)
    assert stats["n_layers"] > 0
    assert stats["compression_ratio"] > 4.5
    assert 3.2 <= stats["effective_bpp"] <= 3.35

    inp = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        out = model(input_ids=inp)
        assert out.logits.shape == (2, 12, 256)
        assert torch.isfinite(out.logits).all()
        gen = model.generate(inp, max_new_tokens=6, do_sample=False, pad_token_id=0)
        assert gen.shape == (2, 18)


@pytest.mark.skipif(not triton_available(), reason="Requires Triton + CUDA GPU")
def test_triton_kernel_matches_pytorch_reference():
    from dihedral_llm.quant.e8_triton import (
        e8_voronoi_dequant_triton,
        e8_voronoi_gemv_triton,
    )

    torch.manual_seed(99)
    # Test both small N (Split-K > 1) and large N (Split-K == 1 or 2) with non-multiple-of-64 N
    for n, k in ((128, 256), (256, 1536), (4096, 512), (195, 256)):
        for bits in (2, 3, 4):
            lin = nn.Linear(k, n, bias=True).cuda().half()
            packed_lin = PackedE8Linear.from_linear(
                lin, bits=bits, group_size=64, seed=13, refine_scale=True, codec="voronoi"
            )
            w_ref = packed_lin.unpack_weight(apply_rht_inverse=False, out_dtype=torch.float16)
            w_tri = e8_voronoi_dequant_triton(
                packed_lin.packed_weight,
                packed_lin.scales,
                bits=bits,
                group_size=64,
                out_dtype=torch.float16,
            )
            assert torch.allclose(w_tri, w_ref, atol=1e-2, rtol=1e-2), f"dequant {n}x{k} b={bits}"

            x_rot = torch.randn(4, k, device="cuda", dtype=torch.float16)
            y_ref = F.linear(x_rot, w_ref, packed_lin.bias)
            y_tri = e8_voronoi_gemv_triton(
                x_rot,
                packed_lin.packed_weight,
                packed_lin.scales,
                bits=bits,
                group_size=64,
                bias=packed_lin.bias,
            )
            assert torch.allclose(y_tri, y_ref, atol=6e-2, rtol=6e-2), (
                f"gemv {n}x{k} b={bits} max_diff={(y_tri - y_ref).abs().max().item()}"
            )
