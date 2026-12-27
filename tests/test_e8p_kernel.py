"""Tests for 2 KiB L1-resident E8P & Residual-E8 codec and Triton CUDA kernels."""

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.quant import (
    PackedE8Linear,
    decode_e8_root_8bit,
    decode_e8p_16bit,
    encode_e8p_16bit,
    extract_submodules,
    install_submodules,
    load_packed_e8_layers,
    pack_e8p_weight,
    pack_model_linear_weights,
    quantize_scalar_rtn,
    save_packed_e8_layers,
    triton_available,
    unpack_e8p_weight,
)
from dihedral_llm.quant.e8p_codec import get_e8_root_tables


def _sqnr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = x.double().pow(2).mean().item()
    err = (x.double() - x_hat.double()).pow(2).mean().item()
    return 10.0 * math.log10(sig / max(err, 1e-18))


def test_all_65536_e8p_codewords_are_valid_e8():
    codes = torch.arange(65536, dtype=torch.int64).to(torch.uint16)
    pts = decode_e8p_16bit(codes)
    assert pts.shape == (65536, 8)
    two_q = torch.round(2.0 * pts).to(torch.int64)
    # Must match 2*pts exactly, all coords odd, sum(2*q) divisible by 4
    assert torch.allclose(2.0 * pts, two_q.float(), atol=1e-6)
    assert ((two_q.abs() % 2) == 1).all()
    assert ((two_q.sum(dim=-1) % 4) == 0).all()


def test_encode_e8p_fastpath_exact_with_outliers():
    g = torch.Generator().manual_seed(42)
    x = torch.randn(512, 8, generator=g) * 1.4
    # Inject extreme outliers (forces fallback path) and exact in-codebook points (fast path)
    x[0] = 100.0
    x[1] = torch.tensor([-50.0, 20.0, -3.0, 4.0, 1.0, -2.0, 8.0, -9.0])
    x[2:10] = decode_e8p_16bit(torch.tensor([0, 7, 123, 511, 1024, 32768, 50000, 65535], dtype=torch.uint16))
    codes, q = encode_e8p_16bit(x)
    q_dec = decode_e8p_16bit(codes)
    assert torch.allclose(q, q_dec, atol=1e-6)
    # In-codebook points must round-trip identically
    assert torch.allclose(q[2:10], x[2:10], atol=1e-6)


def test_e8_root_lut_matches_240_roots_plus_origin():
    idx = torch.arange(256, dtype=torch.uint8)
    vecs = decode_e8_root_8bit(idx)
    roots_f, lut_packed, _ = get_e8_root_tables(torch.device("cpu"))
    assert lut_packed.numel() * lut_packed.element_size() == 1024
    assert torch.allclose(vecs, roots_f, atol=1e-6)
    # Origin at index 0, 240 roots of norm^2 == 2 at indices 1..240
    assert (vecs[0] == 0).all()
    nsq = vecs[1:241].pow(2).sum(dim=-1)
    assert torch.allclose(nsq, torch.full_like(nsq, 2.0), atol=1e-6)
    # All 240 roots distinct
    uniq = torch.unique(torch.round(2.0 * vecs[1:241]).to(torch.int64), dim=0)
    assert uniq.shape[0] == 240


def test_e8p_sqnr_beats_rot_scalar():
    g = torch.Generator().manual_seed(2026)
    x_gauss = torch.randn(1024, 64, generator=g)

    z = torch.randn(1024, 64, generator=g)
    chi2 = torch.randn(1024, 64, 3, generator=g).pow(2).sum(dim=-1)
    x_heavy = z / torch.sqrt(chi2 / 3.0)
    x_heavy = x_heavy / x_heavy.std()

    min_gain = {
        "gaussian": {2: 0.90, 3: 0.95, 4: 1.00},
        "student_t3": {2: 0.70, 3: 0.70, 4: 0.40},
    }
    for name, x in (("gaussian", x_gauss), ("student_t3", x_heavy)):
        for b in (2, 3, 4):
            p, a, sc, shape, pad = pack_e8p_weight(x, bits=b, group_size=64, seed=7, refine_scale=False)
            xh = unpack_e8p_weight(
                p, a, sc, bits=b, group_size=64, orig_shape=shape,
                pad=pad, seed=7, apply_rht_inverse=True, out_dtype=torch.float32,
            )
            x_rs = quantize_scalar_rtn(x, bits=b, group_size=64, rotate=True, seed=7)
            sqnr_e8p = _sqnr_db(x, xh)
            sqnr_rs = _sqnr_db(x, x_rs)
            assert sqnr_e8p - sqnr_rs > min_gain[name][b], (
                f"{name} b={b}: e8p {sqnr_e8p:.2f} vs rot_scalar {sqnr_rs:.2f}"
            )


def test_packed_e8p_linear_folding_and_bpp():
    torch.manual_seed(17)
    for bits in (2, 3, 4):
        lin = nn.Linear(128, 64, bias=True).float()
        plin = PackedE8Linear.from_linear(lin, bits=bits, group_size=64, seed=3, refine_scale=True, codec="e8p")
        expected_bpp = bits + 16.0 / 64.0
        assert abs(plin.effective_bpp() - expected_bpp) < 1e-6

        w_unp = plin.unpack_weight(apply_rht_inverse=True, out_dtype=torch.float32)
        x = torch.randn(2, 5, 128, dtype=torch.float32)
        y_fold = plin(x)
        y_exp = F.linear(x, w_unp, plin.bias.float())
        assert torch.allclose(y_fold, y_exp, atol=1e-3, rtol=1e-3)


def test_pack_model_e8p_qwen2():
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
    stats = pack_model_linear_weights(
        model,
        bits=3,
        group_size=64,
        refine_scale=True,
        codec="e8p",
        target_device=torch.device("cpu"),
    )
    assert stats["compression_ratio"] > 4.5
    inp = torch.randint(0, 256, (2, 10))
    with torch.no_grad():
        out = model(input_ids=inp)
        assert out.logits.shape == (2, 10, 256)
        assert torch.isfinite(out.logits).all()


@pytest.mark.skipif(not triton_available(), reason="Requires Triton + CUDA GPU")
def test_e8p_triton_matches_pytorch_reference():
    from dihedral_llm.quant.e8p_triton import (
        e8p_dequant_t_triton,
        e8p_dequant_triton,
        e8p_gemv_triton,
    )

    torch.manual_seed(123)
    for n, k in ((128, 256), (256, 1536), (4096, 512), (195, 256)):
        for bits in (2, 3, 4):
            lin = nn.Linear(k, n, bias=True).cuda().half()
            plin = PackedE8Linear.from_linear(
                lin, bits=bits, group_size=64, seed=19, refine_scale=True, codec="e8p"
            )
            w_ref = plin.unpack_weight(apply_rht_inverse=False, out_dtype=torch.float16)
            w_tri = e8p_dequant_triton(
                plin.packed_weight,
                plin.packed_aux,
                plin.scales,
                bits=bits,
                group_size=64,
                out_dtype=torch.float16,
            )
            assert torch.allclose(w_tri, w_ref, atol=1e-2, rtol=1e-2), f"dequant {n}x{k} b={bits}"

            w_tri_t = e8p_dequant_t_triton(
                plin.packed_weight,
                plin.packed_aux,
                plin.scales,
                bits=bits,
                group_size=64,
                out_dtype=torch.float16,
            )
            assert torch.allclose(w_tri_t, w_ref.T, atol=1e-2, rtol=1e-2), f"dequant_t {n}x{k} b={bits}"

            for m in (1, 4, 8, 16, 32):
                x = torch.randn(m, k, device="cuda", dtype=torch.float16)
                y_full_ref = F.linear(x, plin.unpack_weight(apply_rht_inverse=True, out_dtype=torch.float16), plin.bias)
                y_full_mod = plin(x)
                assert torch.allclose(y_full_mod, y_full_ref, atol=8e-2, rtol=8e-2), (
                    f"PackedE8Linear {n}x{k} b={bits} m={m} max_diff={(y_full_mod - y_full_ref).abs().max().item()}"
                )
                if m <= 4:
                    y_ref = F.linear(x, w_ref, plin.bias)
                    y_tri = e8p_gemv_triton(
                        x,
                        plin.packed_weight,
                        plin.packed_aux,
                        plin.scales,
                        bits=bits,
                        group_size=64,
                        bias=plin.bias,
                    )
                    assert torch.allclose(y_tri, y_ref, atol=6e-2, rtol=6e-2), (
                        f"gemv/batched {n}x{k} b={bits} m={m} max_diff={(y_tri - y_ref).abs().max().item()}"
                    )


def test_e8p_save_load_swap_roundtrip(tmp_path):
    for bits in (2, 3, 4):
        torch.manual_seed(99 + bits)
        base = nn.Sequential(
            nn.Linear(64, 64, bias=True),
            nn.GELU(),
            nn.Linear(64, 128, bias=False),
        ).eval()
        orig_copy = nn.Sequential(
            nn.Linear(64, 64, bias=True),
            nn.GELU(),
            nn.Linear(64, 128, bias=False),
        ).eval()
        orig_copy.load_state_dict(base.state_dict())

        x = torch.randn(2, 64)
        with torch.no_grad():
            y_fp = orig_copy(x)

        pack_model_linear_weights(
            base, bits=bits, group_size=64, refine_scale=False, codec="e8p", exclude=()
        )
        with torch.no_grad():
            y_packed = base(x)

        out_dir = tmp_path / f"e8p_{bits}b"
        manifest = save_packed_e8_layers(base, str(out_dir), metadata={"bits": bits})
        assert manifest["n_layers"] == 2

        loaded_map, loaded_manifest = load_packed_e8_layers(str(out_dir), device="cpu")
        assert loaded_manifest["metadata"]["bits"] == bits
        assert set(loaded_map.keys()) == {"0", "2"}

        fp_layers = extract_submodules(orig_copy, ["0", "2"])
        install_submodules(orig_copy, loaded_map, target_device=torch.device("cpu"))
        with torch.no_grad():
            y_reloaded = orig_copy(x)
        assert torch.allclose(y_packed, y_reloaded, atol=0.0, rtol=0.0)

        install_submodules(orig_copy, fp_layers, target_device=torch.device("cpu"))
        with torch.no_grad():
            y_restored = orig_copy(x)
        assert torch.allclose(y_fp, y_restored, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not triton_available(), reason="Requires Triton + CUDA GPU")
def test_encode_e8p_16bit_triton_matches_cpu_reference_bit_exact():
    from dihedral_llm.quant.e8p_triton import encode_e8p_16bit_triton

    g = torch.Generator().manual_seed(2026)
    x_cpu = torch.randn(4096, 8, generator=g) * 1.8
    x_cpu[0] = 100.0
    x_cpu[1] = torch.tensor([-50.0, 20.0, -3.0, 4.0, 1.0, -2.0, 8.0, -9.0])
    c_cpu, q_cpu = encode_e8p_16bit(x_cpu)
    c_tri, q_tri = encode_e8p_16bit_triton(x_cpu.cuda())
    assert torch.equal(c_tri.cpu(), c_cpu)
    assert torch.equal(q_tri.cpu(), q_cpu)


def test_vllm_config_and_cudagraph_imports_cleanly():
    from dihedral_llm.quant import (
        CUDAGraphE8Decoder,
        DihedralE8PConfig,
        DihedralE8PLinearMethod,
        cuda_ext_available,
        vllm_available,
    )

    cfg = DihedralE8PConfig.from_config({"rmsnorm_folded": True, "metadata": {"bits": 4, "group_size": 64}})
    assert cfg.get_name() == "dihedral_e8p"
    assert cfg.bits == 4 and cfg.group_size == 64 and cfg.rmsnorm_folded is True
    assert cfg.get_min_capability() == 75
    lin = nn.Linear(64, 128, bias=False)
    method = cfg.get_quant_method(lin, "model.layers.0.mlp.down_proj")
    assert isinstance(method, DihedralE8PLinearMethod)
    assert cfg.get_quant_method(lin, "lm_head") is None
    assert isinstance(vllm_available(), bool)
    assert isinstance(cuda_ext_available(), bool)
    assert CUDAGraphE8Decoder is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU + nvcc")
def test_e8p_cuda_cpp_matches_pytorch_reference():
    from dihedral_llm.quant import cuda_ext_available, e8p_dequant_t_cuda, e8p_gemv_cuda
    from dihedral_llm.quant.e8_quant import _get_rht_signs

    if not cuda_ext_available():
        pytest.skip("CUDA C++ extension unavailable")
    torch.manual_seed(77)
    for dt in (torch.float16, torch.bfloat16):
        for bits in (2, 3, 4):
            lin = nn.Linear(256, 195, bias=True).cuda().to(dt)
            plin = PackedE8Linear.from_linear(lin, bits=bits, group_size=64, seed=19, refine_scale=False, codec="e8p")
            w_rot_ref = plin.unpack_weight(apply_rht_inverse=False, out_dtype=torch.float32)
            w_unp_ref = plin.unpack_weight(apply_rht_inverse=True, out_dtype=torch.float32)
            w_t = e8p_dequant_t_cuda(plin.packed_weight, plin.packed_aux, plin.scales, bits=bits, group_size=64, out_dtype=dt)
            assert torch.allclose(w_t.T.float(), w_rot_ref, atol=5e-2, rtol=5e-2)
            signs = _get_rht_signs(64, 19, lin.weight.device, torch.float32).contiguous()
            for m in (1, 4, 8):
                x = torch.randn(m, 256, device="cuda", dtype=dt)
                y_cu = e8p_gemv_cuda(
                    x, plin.packed_weight, plin.packed_aux, plin.scales,
                    bits=bits, group_size=64, bias=plin.bias, rht_signs=signs,
                ).float()
                y_ref = F.linear(x.float(), w_unp_ref, plin.bias.float())
                rel = (y_cu - y_ref).norm().item() / y_ref.norm().clamp_min(1e-6).item()
                assert rel < 0.015, f"dt={dt} b={bits} m={m} rel={rel}"
