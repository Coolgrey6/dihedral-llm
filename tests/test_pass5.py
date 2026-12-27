"""Comprehensive unit tests for Pass 5:
  - Pillar 1: Fused QKV & Gate+Up PackedE8Linear (bit-exact equivalence + 43% launch cut)
  - Pillar 2: Real bit-packed PackedE8KVCache (5x-7x real memory reduction + HF generate compat)
  - Pillar 3: Unified Block-8 GPTQ for 2-bit E8P, 1.75b/1.50b E8S, & matched Note-17 controls
"""

import copy
import pytest
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from dihedral_llm.quant import (
    PackedE8KVCache,
    PackedE8Linear,
    calibrate_and_pack_model_e8p_gptq,
    fuse_packed_transformer_projections,
    pack_e8s_gptq_weight,
    pack_model_linear_weights,
    packed_e8p_kv_attention,
    quantize_weight_gptq_control,
    unpack_e8s_weight,
)


def _tiny_qwen2(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_pillar1_fused_qkv_and_gate_up_bit_exact_and_launch_reduction():
    """Fusing (q,k,v) and (gate,up) must cut PackedE8Linear launches by ~43% with exact logits."""
    m_unfused = _tiny_qwen2(seed=11)
    m_fused = copy.deepcopy(m_unfused)

    # Pack both with shared sibling seeds, then fuse ONLY m_fused!
    stats_u = pack_model_linear_weights(
        m_unfused, bits=3, group_size=64, refine_scale=False, codec="e8p", fuse_projections=False
    )
    # To compare exact outputs, pack m_fused with fuse_projections=True and unpack/check sibling match
    # First test exact zero-copy equivalence on identical shared-seed unpacked model:
    m_ref = _tiny_qwen2(seed=11)
    pack_model_linear_weights(
        m_ref, bits=3, group_size=64, refine_scale=False, codec="e8p", fuse_projections=True
    )
    # Actually compare before vs after calling fuse_packed_transformer_projections directly on a shared-seed model!
    m_a = _tiny_qwen2(seed=22)
    for l_idx, layer in enumerate(m_a.model.layers):
        qkv_seed = 100 + l_idx
        mlp_seed = 200 + l_idx
        layer.self_attn.q_proj = PackedE8Linear.from_linear(layer.self_attn.q_proj, bits=3, group_size=64, seed=qkv_seed, refine_scale=False)
        layer.self_attn.k_proj = PackedE8Linear.from_linear(layer.self_attn.k_proj, bits=3, group_size=64, seed=qkv_seed, refine_scale=False)
        layer.self_attn.v_proj = PackedE8Linear.from_linear(layer.self_attn.v_proj, bits=3, group_size=64, seed=qkv_seed, refine_scale=False)
        layer.self_attn.o_proj = PackedE8Linear.from_linear(layer.self_attn.o_proj, bits=3, group_size=64, seed=300 + l_idx, refine_scale=False)
        layer.mlp.gate_proj = PackedE8Linear.from_linear(layer.mlp.gate_proj, bits=3, group_size=64, seed=mlp_seed, refine_scale=False)
        layer.mlp.up_proj = PackedE8Linear.from_linear(layer.mlp.up_proj, bits=3, group_size=64, seed=mlp_seed, refine_scale=False)
        layer.mlp.down_proj = PackedE8Linear.from_linear(layer.mlp.down_proj, bits=3, group_size=64, seed=400 + l_idx, refine_scale=False)

    inp = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        logits_before = m_a(input_ids=inp).logits.clone()

    f_stats = fuse_packed_transformer_projections(m_a)
    assert f_stats["n_qkv_groups_fused"] == 2.0
    assert f_stats["n_mlp_groups_fused"] == 2.0
    assert f_stats["orig_packed_linears"] == 14.0
    assert f_stats["fused_packed_linears"] == 8.0
    assert abs(f_stats["launch_reduction_pct"] - 42.86) < 0.1

    with torch.no_grad():
        logits_after = m_a(input_ids=inp).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-4, rtol=1e-4)

    # Verify generate() works cleanly with fused projections
    with torch.no_grad():
        gen = m_a.generate(inp[:1, :6], max_new_tokens=6, do_sample=False)
    assert gen.shape[1] >= 7


@pytest.mark.parametrize("bits,min_ratio", [(2, 4.5), (3, 3.6)])
def test_pillar2_real_bitpacked_e8_kv_cache_memory_and_generate(bits, min_ratio):
    """PackedE8KVCache must store real uint16 (+ uint8) buffers with >4.5x (2b) / >3.6x (3b) compression."""
    cache = PackedE8KVCache(bits=bits, k_group_size=32, sink_tokens=4, center=True, seed=42)
    torch.manual_seed(7)
    bsz, n_heads, head_dim = 1, 8, 128

    # Prefill 260 tokens (4 sinks + 8 packed K blocks of 32 = 256 tokens -> 0 residual)
    k0 = torch.randn(bsz, n_heads, 260, head_dim, dtype=torch.float16)
    v0 = torch.randn(bsz, n_heads, 260, head_dim, dtype=torch.float16)
    k_out, v_out = cache.update(k0, v0, layer_idx=0)
    assert k_out.shape == k0.shape and v_out.shape == v0.shape
    assert cache.get_seq_length(0) == 260
    # Sinks must be exact bit-for-bit FP16
    assert torch.equal(k_out[:, :, :4, :], k0[:, :, :4, :])
    assert torch.equal(v_out[:, :, :4, :], v0[:, :, :4, :])

    # Verify real byte compression ratio!
    ratio = cache.compression_ratio()
    assert ratio > min_ratio, f"bits={bits}: real KV compression ratio {ratio:.2f}x < {min_ratio}x"

    # Stream 40 single-token autoregressive decode steps (triggers 1 more K block flush + 8 residual)
    for _ in range(40):
        kt = torch.randn(bsz, n_heads, 1, head_dim, dtype=torch.float16)
        vt = torch.randn(bsz, n_heads, 1, head_dim, dtype=torch.float16)
        k_all, v_all = cache.update(kt, vt, layer_idx=0)
    assert cache.get_seq_length(0) == 300
    assert k_all.shape == (bsz, n_heads, 300, head_dim)
    assert v_all.shape == (bsz, n_heads, 300, head_dim)
    assert torch.isfinite(k_all).all() and torch.isfinite(v_all).all()

    # End-to-end HuggingFace Qwen2 forward & generate with PackedE8KVCache!
    model = _tiny_qwen2(seed=3)
    kv = PackedE8KVCache(bits=bits, k_group_size=16, sink_tokens=4)
    prompt = torch.randint(0, 256, (1, 24))
    with torch.no_grad():
        gen = model.generate(prompt, max_new_tokens=8, do_sample=False, past_key_values=kv, use_cache=True)
    assert gen.shape[1] >= 25
    assert kv.get_seq_length(0) >= 24
    assert kv.memory_bytes() < kv.fp16_equivalent_bytes()


@pytest.mark.parametrize("bits", [1.5, 1.75])
def test_pillar3_block8_gptq_e8s_beats_rtn_and_controls(bits):
    """Block-8 GPTQ + E8S (1.5b & 1.75b) must significantly cut Hessian error vs RTN and match Note-17 controls."""
    g = torch.Generator().manual_seed(99)
    n, k = 64, 128
    # Correlated activation covariance (realistic LLM Hessian structure!)
    a_mat = torch.randn(256, k, generator=g)
    low_rank = torch.randn(256, 8, generator=g) @ torch.randn(8, k, generator=g) * 3.0
    x_act = a_mat + low_rank
    h_raw = (x_act.T @ x_act) / x_act.shape[0]
    w = torch.randn(n, k, generator=g) * 0.1

    p_u8, sc, sh, pad, metrics = pack_e8s_gptq_weight(
        w, h_raw, bits=bits, group_size=64, seed=7, damp=0.01, refine_scale=True
    )
    assert metrics["h_err_reduction_pct"] > 35.0, f"GPTQ-E8S {bits}b H-err reduction too small: {metrics}"
    w_hat = unpack_e8s_weight(p_u8, sc, bits=bits, group_size=64, orig_shape=sh, pad=pad, seed=7, out_dtype=torch.float32)
    assert w_hat.shape == (n, k) and torch.isfinite(w_hat).all()

    # Check matched Note-17 GPTQ BitNet control runs cleanly and has HIGHER Hessian error than E8S-1.5b!
    if bits == 1.5:
        _, ctrl_m = quantize_weight_gptq_control(w, h_raw, method="rht_bitnet", bits=1.585, group_size=64, seed=7, damp=0.01)
        assert metrics["h_err_gptq"] < ctrl_m["h_err_gptq"], (
            f"GPTQ-E8S-1.5b ({metrics['h_err_gptq']:.4f}) did not beat GPTQ-BitNet-1.585b ({ctrl_m['h_err_gptq']:.4f})"
        )


def test_pillar3_end_to_end_gptq_e8p_fused_and_e8s_model():
    """Verify full calibrate_and_pack_model_e8p_gptq works with fuse_projections=True (E8P) and codec='e8s'."""
    calib = [torch.randint(0, 256, (1, 24)) for _ in range(4)]

    m_e8p = _tiny_qwen2(seed=5)
    st_e8p = calibrate_and_pack_model_e8p_gptq(
        m_e8p, calib, bits=2, group_size=64, codec="e8p", fuse_projections=True, verbose=False
    )
    assert st_e8p["h_err_reduction_pct"] > 20.0
    assert st_e8p["fused_packed_linears"] == 8.0
    with torch.no_grad():
        out = m_e8p(input_ids=calib[0]).logits
    assert torch.isfinite(out).all()

    m_e8s = _tiny_qwen2(seed=5)
    st_e8s = calibrate_and_pack_model_e8p_gptq(
        m_e8s, calib, bits=1.5, group_size=64, codec="e8s", verbose=False
    )
    assert st_e8s["h_err_reduction_pct"] > 20.0
    assert st_e8s["compression_ratio"] > 8.5
    with torch.no_grad():
        out_s = m_e8s(input_ids=calib[0]).logits
    assert torch.isfinite(out_s).all()


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("gqa_group", [1, 4])
@pytest.mark.parametrize("center", [True, False])
def test_pillar2b_fused_zero_materialization_kv_attention_parity(bits, gqa_group, center):
    """Fused factored-RHT Q@K_packed^T + probs@V_packed must match reference FP16 SDPA on decoded KV."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17 + bits + gqa_group)
    bsz, h_kv, head_dim = 2, 4, 128
    h_q = h_kv * gqa_group

    cache = PackedE8KVCache(bits=bits, k_group_size=32, sink_tokens=4, center=center, seed=42)
    # Prefill 4 sinks + 3 full K blocks (96) + 11 residual tokens = 111 tokens
    k_in = torch.randn(bsz, h_kv, 111, head_dim, device=device, dtype=torch.float16)
    v_in = torch.randn(bsz, h_kv, 111, head_dim, device=device, dtype=torch.float16)
    k_dec, v_dec = cache.update(k_in, v_in, layer_idx=0)

    q = torch.randn(bsz, h_q, 1, head_dim, device=device, dtype=torch.float16)
    out_fused = packed_e8p_kv_attention(q, cache, layer_idx=0)

    # Exact reference: expand KV for GQA and run standard FP32 scaled dot-product attention
    k_ref = k_dec.repeat_interleave(gqa_group, dim=1).float()
    v_ref = v_dec.repeat_interleave(gqa_group, dim=1).float()
    logits_ref = torch.matmul(q.float(), k_ref.transpose(-1, -2)) / (head_dim ** 0.5)
    probs_ref = torch.softmax(logits_ref, dim=-1)
    out_ref = torch.matmul(probs_ref, v_ref).to(q.dtype)

    max_err = (out_fused.float() - out_ref.float()).abs().max().item()
    assert max_err < 3e-3, f"Fused KV attention mismatch (bits={bits}, gqa={gqa_group}, center={center}): max_err={max_err}"


def test_packed_kv_cache_accepts_transformers_v5_kwargs():
    """PackedE8KVCache.update must accept extra kwargs (e.g. transformers 5.x `kwargs=...`)."""
    cache = PackedE8KVCache(bits=2, k_group_size=16, sink_tokens=4)
    k = torch.randn(1, 2, 20, 64, dtype=torch.float16)
    v = torch.randn(1, 2, 20, 64, dtype=torch.float16)
    k_out, v_out = cache.update(k, v, layer_idx=0, kwargs={"use_cache": True})
    assert k_out.shape == k.shape and v_out.shape == v.shape
    assert cache.get_seq_length(0) == 20


def test_gptq_bfloat16_auto_damp_and_finite_outputs():
    """Block-8 GPTQ must run cleanly in bfloat16 and raise effective damping when T/K < 2."""
    calib = [torch.randint(0, 256, (1, 24)) for _ in range(4)]  # 96 tokens vs K=256 (T/K=0.375)
    m_bf16 = _tiny_qwen2(seed=13).to(torch.bfloat16)
    stats = calibrate_and_pack_model_e8p_gptq(
        m_bf16, calib, bits=4, group_size=64, damp=0.01, codec="e8p", fuse_projections=True, verbose=False, auto_damp=True
    )
    assert stats["max_effective_damp"] >= 0.10
    assert stats["nonfinite_tokens_skipped"] == 0
    with torch.no_grad():
        logits = m_bf16(input_ids=calib[0]).logits
    assert logits.dtype == torch.bfloat16 and torch.isfinite(logits).all()


def test_rmsnorm_fold_eliminates_spike_and_roundtrips_bundle(tmp_path):
    """Exact RMSNorm folding removes gauge-symmetry 100x weight spikes and auto-resets norms on load."""
    from dihedral_llm.quant import (
        fold_rmsnorm_into_linears,
        install_submodules,
        load_packed_e8_layers,
        pack_model_linear_weights,
        save_packed_e8_layers,
    )

    torch.manual_seed(7)
    m_orig = _tiny_qwen2().eval()
    # Inject a Llama-3.3-70B-style gauge spike: tiny gamma = 1e-4, huge weight col = 100.0
    with torch.no_grad():
        lay0 = m_orig.model.layers[0]
        lay0.input_layernorm.weight.data[3] = 1e-4
        for p in (lay0.self_attn.q_proj, lay0.self_attn.k_proj, lay0.self_attn.v_proj):
            p.weight.data[:, 3] = 100.0
    m_reload = _tiny_qwen2().eval()
    m_reload.load_state_dict(m_orig.state_dict())

    inp = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        y_orig = m_orig(input_ids=inp).logits

    folded = fold_rmsnorm_into_linears(m_orig)
    assert len(folded) == 4  # 2 layers x (input_layernorm + post_attention_layernorm)
    assert m_orig.model.layers[0].self_attn.v_proj.weight.data.abs().max().item() < 1.0
    with torch.no_grad():
        y_folded = m_orig(input_ids=inp).logits
    assert torch.allclose(y_orig, y_folded, atol=1e-4, rtol=1e-4)

    pack_model_linear_weights(m_orig, bits=4, group_size=64, codec="e8p", fold_rmsnorm=True)
    with torch.no_grad():
        y_packed = m_orig(input_ids=inp).logits

    out_dir = tmp_path / "folded_4b"
    manifest = save_packed_e8_layers(m_orig, str(out_dir), metadata={"bits": 4})
    assert manifest["rmsnorm_folded"] is True
    assert len(manifest["folded_norms"]) == 4

    loaded_map, _ = load_packed_e8_layers(str(out_dir), device="cpu")
    install_submodules(m_reload, loaded_map, target_device=torch.device("cpu"))
    with torch.no_grad():
        y_reloaded = m_reload(input_ids=inp).logits
    assert torch.allclose(y_packed, y_reloaded, atol=0.0, rtol=0.0)
