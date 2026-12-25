"""Unit tests for Block-8 Hessian-calibrated GPTQ / LDLQ + E8P quantization."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.quant import (
    PackedE8Linear,
    calibrate_and_pack_model_e8p_gptq,
    load_packed_e8_layers,
    pack_linear_e8p_gptq,
    pack_model_linear_weights,
    rht_forward,
    rotate_hessian,
    save_packed_e8_layers,
)


def test_rotate_hessian_matches_direct_rht():
    torch.manual_seed(0)
    for k in (128, 150):
        x = torch.randn(256, k)
        h_raw = (x.transpose(0, 1) @ x) / x.shape[0]
        h_rot, pad = rotate_hessian(h_raw, group_size=64, seed=11)
        if pad:
            assert h_rot.shape == (k + pad, k + pad)
            xp = F.pad(x, (0, pad))
            xr = rht_forward(xp, block_size=64, seed=11)
            h_dir = (xr.transpose(0, 1) @ xr) / x.shape[0]
            # Unpadded leading blocks [0 : k_aligned] must match exactly; tail includes I_pad
            k_aligned = (k // 64) * 64
            assert torch.allclose(h_rot[:k_aligned, :k_aligned], h_dir[:k_aligned, :k_aligned], atol=1e-4, rtol=1e-4)
            # And rotating the padded identity contribution explicitly matches to 1e-4
            eye_tail = torch.zeros(k + pad, k + pad)
            eye_tail[k:, k:] = torch.eye(pad)
            t1 = rht_forward(eye_tail, block_size=64, seed=11)
            eye_rot = rht_forward(t1.transpose(0, 1).contiguous(), block_size=64, seed=11).transpose(0, 1)
            assert torch.allclose(h_rot, h_dir + eye_rot, atol=1e-4, rtol=1e-4)
        else:
            xr = rht_forward(x, block_size=64, seed=11)
            h_dir = (xr.transpose(0, 1) @ xr) / x.shape[0]
            assert torch.allclose(h_rot, h_dir, atol=1e-4, rtol=1e-4)
        assert torch.allclose(h_rot, h_rot.transpose(0, 1), atol=1e-5)


def test_block8_gptq_reduces_output_mse_vs_rtn():
    torch.manual_seed(42)
    n, k = 128, 256
    # Strongly correlated anisotropic activations (realistic LLM hidden states)
    z = torch.randn(1024, k)
    eig = 1.0 / (1.0 + 0.5 * torch.arange(k, dtype=torch.float32))
    q_orth, _ = torch.linalg.qr(torch.randn(k, k))
    x = (z * eig) @ q_orth
    h_raw = (x.transpose(0, 1) @ x) / x.shape[0]

    lin = nn.Linear(k, n, bias=True).float()
    with torch.no_grad():
        y_ref = lin(x)

    for bits in (2, 3, 4):
        p_rtn = PackedE8Linear.from_linear(lin, bits=bits, group_size=64, seed=7, refine_scale=True, codec="e8p")
        p_gptq, metrics = pack_linear_e8p_gptq(
            lin, h_raw, bits=bits, group_size=64, seed=7, damp=0.01, refine_scale=True
        )
        with torch.no_grad():
            y_rtn = p_rtn(x)
            y_gptq = p_gptq(x)
        mse_rtn = (y_rtn - y_ref).pow(2).mean().item()
        mse_gptq = (y_gptq - y_ref).pow(2).mean().item()
        assert mse_gptq < mse_rtn * (0.80 if bits in (2, 3) else 0.90), (
            f"bits={bits}: mse_gptq={mse_gptq:.6f} vs mse_rtn={mse_rtn:.6f}"
        )
        assert abs(p_gptq.effective_bpp() - p_rtn.effective_bpp()) < 1e-6
        assert metrics["h_err_reduction_pct"] > 0.0


def test_calibrate_and_pack_tiny_qwen2_and_llama_gptq(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    for arch_name, cfg_cls, model_cls in (
        ("qwen2", Qwen2Config, Qwen2ForCausalLM),
        ("llama", LlamaConfig, LlamaForCausalLM),
    ):
        torch.manual_seed(123)
        cfg = cfg_cls(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        fp_model = model_cls(cfg).eval()
        gptq_model = model_cls(cfg).eval()
        rtn_model = model_cls(cfg).eval()
        gptq_model.load_state_dict(fp_model.state_dict())
        rtn_model.load_state_dict(fp_model.state_dict())

        calib = [torch.randint(0, 256, (2, 32)) for _ in range(4)]

        # 3-bit compression + finite logits + safetensors roundtrip
        stats3 = calibrate_and_pack_model_e8p_gptq(
            gptq_model,
            calib,
            bits=3,
            group_size=64,
            refine_scale=True,
            target_device=torch.device("cpu"),
            verbose=False,
        )
        assert stats3["compression_ratio"] > 4.5, f"{arch_name}: {stats3}"
        assert stats3["h_err_reduction_pct"] > 0.0, f"{arch_name}: {stats3}"

        inp = calib[0]
        with torch.no_grad():
            logits_g = gptq_model(input_ids=inp).logits
        assert torch.isfinite(logits_g).all()

        save_dir = tmp_path / f"{arch_name}_3b_gptq"
        save_packed_e8_layers(gptq_model, str(save_dir), metadata={"arch": arch_name, "bits": 3})
        loaded, meta = load_packed_e8_layers(str(save_dir), device="cpu")
        assert meta["n_layers"] == int(stats3["n_layers"])
        assert len(loaded) == int(stats3["n_layers"])

        # Verify 2-bit GPTQ improves logit MSE vs 2-bit RTN on calibration batch
        m2_g = model_cls(cfg).eval()
        m2_r = model_cls(cfg).eval()
        m2_g.load_state_dict(fp_model.state_dict())
        m2_r.load_state_dict(fp_model.state_dict())
        calibrate_and_pack_model_e8p_gptq(
            m2_g, calib, bits=2, group_size=64, refine_scale=False,
            target_device=torch.device("cpu"), verbose=False,
        )
        pack_model_linear_weights(
            m2_r, bits=2, group_size=64, refine_scale=False, codec="e8p",
            target_device=torch.device("cpu"),
        )
        with torch.no_grad():
            y_fp = fp_model(input_ids=inp).logits
            y_g = m2_g(input_ids=inp).logits
            y_r = m2_r(input_ids=inp).logits
        err_g = (y_g - y_fp).pow(2).mean().item()
        err_r = (y_r - y_fp).pow(2).mean().item()
        assert err_g < err_r, f"{arch_name} 2b: GPTQ err={err_g:.5f} >= RTN err={err_r:.5f}"
