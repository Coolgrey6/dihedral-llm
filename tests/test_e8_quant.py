"""Tests for fast O(8) Conway-Sloane E8 lattice quantization."""

import math
import torch

from dihedral_llm.quant import (
    QuantizedKVCache,
    e8_ball_count,
    e8_ball_kmax,
    nearest_e8,
    nearest_e8_ball,
    quantize_e8_ball,
    quantize_scalar_rtn,
    quantize_tensor,
    rht_forward,
    rht_inverse,
)


def _sqnr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = x.double().pow(2).mean().item()
    err = (x.double() - x_hat.double()).pow(2).mean().item()
    return 10.0 * math.log10(sig / max(err, 1e-18))


def _is_valid_e8(q: torch.Tensor) -> bool:
    qf = q.double()
    is_int = torch.allclose(qf, torch.round(qf), atol=1e-6)
    is_half = torch.allclose(qf - 0.5, torch.round(qf - 0.5), atol=1e-6)
    if not (is_int or is_half):
        return False
    s = qf.sum().item()
    if abs(s - 2.0 * round(s / 2.0)) > 1e-5:
        return False
    nsq = qf.pow(2).sum().item()
    if abs(nsq - 2.0 * round(nsq / 2.0)) > 1e-5:
        return False
    return True


def _enumerate_e8_ball(k_max: int) -> torch.Tensor:
    """Brute-force enumerate all E8 points with ||q||^2 <= 2 * k_max (for small k_max)."""
    pts = []
    # For k_max <= 2, coordinate magnitude <= 2 (integers) or <= 1.5 (half-integers)
    import itertools

    for v in itertools.product(range(-2, 3), repeat=8):
        s2 = sum(c * c for c in v)
        if s2 <= 2 * k_max and sum(v) % 2 == 0:
            pts.append([float(c) for c in v])
    half_vals = [-1.5, -0.5, 0.5, 1.5]
    for v in itertools.product(half_vals, repeat=8):
        s2 = sum(c * c for c in v)
        if s2 <= 2 * k_max + 1e-9 and abs(sum(v) - 2.0 * round(sum(v) / 2.0)) < 1e-6:
            pts.append(list(v))
    return torch.tensor(pts, dtype=torch.float32)


def test_e8_theta_series_and_bit_budgets():
    assert e8_ball_kmax(1) == 1
    assert e8_ball_count(1) == 241
    assert e8_ball_kmax(2) == 5
    assert e8_ball_count(5) == 56881
    for b in (1, 2, 3, 4):
        k = e8_ball_kmax(b)
        cap = 1 << (8 * b)
        assert e8_ball_count(k) <= cap
        assert e8_ball_count(k + 1) > cap


def test_nearest_e8_matches_bruteforce():
    ball = _enumerate_e8_ball(2)
    assert ball.shape[0] == e8_ball_count(2) == 2401

    g = torch.Generator().manual_seed(123)
    x = torch.randn(500, 8, generator=g)
    # Keep norms <= 1.3 so true nearest E8 point lies strictly inside ||q||^2 <= 4
    norms = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    radii = torch.rand(500, 1, generator=g) * 1.3
    x = x * (radii / norms)

    q_fast = nearest_e8(x)
    for row in q_fast:
        assert _is_valid_e8(row), f"Invalid E8 point: {row}"

    dists = torch.cdist(x, ball)
    bf_min = dists.min(dim=-1).values
    fast_dist = (x - q_fast).norm(dim=-1)
    # Distances must match brute-force minimum everywhere (allows exact Voronoi ties)
    assert torch.allclose(fast_dist, bf_min, atol=1e-5), (
        f"max dist gap: {(fast_dist - bf_min).abs().max().item()}"
    )


def test_e8_ball_norm_bound_with_outliers():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(256, 8, generator=g) * 10.0
    # Inject extreme outliers
    x[0] = 1e4
    x[1] = torch.tensor([1e3, -1e3, 500.0, 0.0, -50.0, 200.0, 1.0, -1.0])
    for b in (1, 2, 3, 4):
        k = e8_ball_kmax(b)
        q = nearest_e8_ball(x, k)
        nsq = q.pow(2).sum(dim=-1)
        assert (nsq <= 2.0 * k + 1e-3).all(), f"b={b}: max nsq={nsq.max().item()} > {2*k}"
        for row in q[:20]:
            assert _is_valid_e8(row)


def test_rht_invertibility_and_norm_preservation():
    g = torch.Generator().manual_seed(99)
    x = torch.randn(16, 128, generator=g)
    y = rht_forward(x, block_size=64, seed=42)
    xr = rht_inverse(y, block_size=64, seed=42)
    assert torch.allclose(x, xr, atol=1e-5)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)


def test_gaussian_optimality_and_e8_gain():
    g = torch.Generator().manual_seed(2026)
    x = torch.randn(100_000 // 64, 64, generator=g)

    theo_mse = {1: 0.36338, 2: 0.11885, 3: 0.03744, 4: 0.01154}
    for b in (1, 2, 3, 4):
        xs = quantize_scalar_rtn(x, bits=b, group_size=64, rotate=False, seed=0)
        xrs = quantize_scalar_rtn(x, bits=b, group_size=64, rotate=True, seed=0)
        xe8 = quantize_e8_ball(x, bits=b, group_size=64, rotate=True, seed=0)

        mse_s = (x - xs).pow(2).mean().item()
        assert abs(mse_s - theo_mse[b]) / theo_mse[b] < 0.05, (
            f"b={b}: scalar MSE {mse_s:.5f} vs theoretical {theo_mse[b]:.5f}"
        )

        sqnr_s = _sqnr_db(x, xs)
        sqnr_rs = _sqnr_db(x, xrs)
        sqnr_e8 = _sqnr_db(x, xe8)
        min_gain = {1: 0.40, 2: 0.75, 3: 1.30, 4: 1.60}[b]
        assert sqnr_e8 - sqnr_s > min_gain, f"b={b}: E8 {sqnr_e8:.2f} vs scalar {sqnr_s:.2f}"
        assert sqnr_e8 - sqnr_rs > min_gain, f"b={b}: E8 {sqnr_e8:.2f} vs rot_scalar {sqnr_rs:.2f}"


def test_quantized_kv_cache():
    k = torch.randn(1, 2, 4, 128)
    v = torch.randn(1, 2, 4, 128)

    c_fp16 = QuantizedKVCache(method="fp16")
    ko, vo = c_fp16.update(k.clone(), v.clone(), layer_idx=0)
    assert torch.equal(ko, k)
    assert torch.equal(vo, v)

    c_e8 = QuantizedKVCache(
        method="e8", bits=2, group_size=64, seed=42,
        sink_tokens=0, center=False, outlier_safe=False, k_layout="per_token",
    )
    ko2, vo2 = c_e8.update(k.clone(), v.clone(), layer_idx=0)
    assert ko2.shape == k.shape and vo2.shape == v.shape
    assert not torch.equal(ko2, k)
    assert torch.allclose(
        ko2, quantize_tensor(k, method="e8", bits=2, group_size=64, seed=42), atol=1e-6
    )
    assert torch.allclose(
        vo2, quantize_tensor(v, method="e8", bits=2, group_size=64, seed=43), atol=1e-6
    )


def test_refine_scale_improves_or_matches_and_e8_wins():
    g = torch.Generator().manual_seed(314)
    x_gauss = torch.randn(1024, 64, generator=g)
    z = torch.randn(1024, 64, generator=g)
    chi2 = torch.randn(1024, 64, 3, generator=g).pow(2).sum(dim=-1)
    x_heavy = z / torch.sqrt(chi2 / 3.0)
    x_heavy = x_heavy / x_heavy.std()

    for x in (x_gauss, x_heavy):
        for b in (2, 3, 4):
            sqnrs = {}
            for m in ("scalar", "rot_scalar", "e8"):
                base = quantize_tensor(x, method=m, bits=b, group_size=64, seed=0, refine_scale=False)
                ref = quantize_tensor(x, method=m, bits=b, group_size=64, seed=0, refine_scale=True)
                mse_base = (x.double() - base.double()).pow(2).mean().item()
                mse_ref = (x.double() - ref.double()).pow(2).mean().item()
                assert mse_ref <= mse_base + 1e-12, f"{m} b={b}: refined {mse_ref} > base {mse_base}"
                sqnrs[m] = _sqnr_db(x, ref)
            assert sqnrs["e8"] > sqnrs["rot_scalar"] + 0.5, f"b={b}: {sqnrs}"
            assert sqnrs["e8"] > sqnrs["scalar"] + 0.5, f"b={b}: {sqnrs}"


def test_outlier_safe_and_center_rescue_shifted_outliers():
    g = torch.Generator().manual_seed(77)
    x = torch.randn(1, 2, 32, 128, generator=g)
    # Simulate Qwen2.5 post-RoPE key bias + extreme outlier spikes
    x = x + 25.0
    x[:, :, :, 0] += 50.0

    raw_e8 = quantize_tensor(x, method="e8", bits=4, group_size=128, seed=0, center=False, outlier_safe=False)
    fix_rs = quantize_tensor(x, method="rot_scalar", bits=4, group_size=128, seed=0, center=True, outlier_safe=True)
    fix_e8 = quantize_tensor(x, method="e8", bits=4, group_size=128, seed=0, center=True, outlier_safe=True)

    sqnr_raw = _sqnr_db(x, raw_e8)
    sqnr_fix_rs = _sqnr_db(x, fix_rs)
    sqnr_fix_e8 = _sqnr_db(x, fix_e8)
    assert sqnr_fix_e8 - sqnr_raw > 10.0, f"expected >10 dB rescue, got {sqnr_fix_e8:.2f} vs {sqnr_raw:.2f}"
    assert sqnr_fix_e8 > sqnr_fix_rs, f"expected E8 > rot_scalar, got {sqnr_fix_e8:.2f} vs {sqnr_fix_rs:.2f}"


def test_kv_cache_sink_tokens_preserved():
    g = torch.Generator().manual_seed(55)
    k_pre = torch.randn(1, 2, 10, 128, generator=g)
    v_pre = torch.randn(1, 2, 10, 128, generator=g)
    k_dec = torch.randn(1, 2, 1, 128, generator=g)
    v_dec = torch.randn(1, 2, 1, 128, generator=g)

    cache = QuantizedKVCache(
        method="e8", bits=2, group_size=128, seed=42, sink_tokens=4, k_layout="per_token"
    )
    ko, vo = cache.update(k_pre.clone(), v_pre.clone(), layer_idx=0)
    assert torch.equal(ko[:, :, :4, :], k_pre[:, :, :4, :])
    assert torch.equal(vo[:, :, :4, :], v_pre[:, :, :4, :])
    assert not torch.equal(ko[:, :, 4:, :], k_pre[:, :, 4:, :])
    assert not torch.equal(vo[:, :, 4:, :], v_pre[:, :, 4:, :])

    ko2, vo2 = cache.update(k_dec.clone(), v_dec.clone(), layer_idx=0)
    assert ko2.shape == (1, 2, 11, 128)
    assert torch.equal(ko2[:, :, :4, :], k_pre[:, :, :4, :])
    assert torch.equal(vo2[:, :, :4, :], v_pre[:, :, :4, :])
    assert not torch.equal(ko2[:, :, 10:, :], k_dec)
    assert not torch.equal(vo2[:, :, 10:, :], v_dec)


def test_kivi_per_channel_rescues_200x_key_outliers():
    g = torch.Generator().manual_seed(101)
    k = torch.randn(1, 2, 132, 128, generator=g)
    v = torch.randn(1, 2, 132, 128, generator=g)
    k[:, :, :, 3] = 200.0
    k[:, :, :, 67] = -180.0

    mses = {}
    for meth in ("scalar", "rot_scalar", "e8"):
        cache = QuantizedKVCache(
            method=meth, bits=4, group_size=128, k_layout="per_channel",
            k_group_size=32, sink_tokens=4, center=True, outlier_safe=True, seed=42,
        )
        ko, vo = cache.update(k.clone(), v.clone(), layer_idx=0)
        assert torch.equal(ko[:, :, :4, :], k[:, :, :4, :])
        assert torch.equal(vo[:, :, :4, :], v[:, :, :4, :])
        # Normal channels (10:) on quantized tokens (4:132) must NOT be polluted by 200x outlier channels
        normal_mse = (k[:, :, 4:, 10:] - ko[:, :, 4:, 10:]).double().pow(2).mean().item()
        mses[meth] = normal_mse
        assert normal_mse < 0.02, f"{meth}: normal_mse={normal_mse:.5f} (too high!)"

    assert mses["e8"] < mses["rot_scalar"], f"E8 {mses['e8']:.5f} vs rot_scalar {mses['rot_scalar']:.5f}"
    assert mses["e8"] < mses["scalar"], f"E8 {mses['e8']:.5f} vs scalar {mses['scalar']:.5f}"


def test_kivi_kv_cache_prefill_and_decode_with_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    cache = QuantizedKVCache(
        method="e8", bits=3, group_size=128, k_layout="per_channel",
        k_group_size=32, sink_tokens=4,
    )
    # Prefill T=36 (4 sinks + 32 quantized), then decode 35 tokens crossing another 32-token flush
    inp = torch.randint(0, 512, (1, 36))
    with torch.no_grad():
        out = model(input_ids=inp, past_key_values=cache, use_cache=True)
        assert out.logits.shape == (1, 36, 512)
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(35):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
    assert cache.get_seq_length(0) == 71

    # Batched model.generate with KIVI cache
    xb = torch.randint(0, 512, (4, 16))
    mask = torch.ones_like(xb)
    gen_cache = QuantizedKVCache(
        method="e8", bits=3, group_size=128, k_layout="per_channel",
        k_group_size=32, sink_tokens=4,
    )
    with torch.no_grad():
        gen = model.generate(
            input_ids=xb, attention_mask=mask, past_key_values=gen_cache,
            max_new_tokens=24, do_sample=False, use_cache=True, pad_token_id=0,
        )
    assert gen.shape == (4, 40)
