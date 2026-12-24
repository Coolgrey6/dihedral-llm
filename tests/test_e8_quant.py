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

    c_e8 = QuantizedKVCache(method="e8", bits=2, group_size=64, seed=42)
    ko2, vo2 = c_e8.update(k.clone(), v.clone(), layer_idx=0)
    assert ko2.shape == k.shape and vo2.shape == v.shape
    assert not torch.equal(ko2, k)
    assert torch.allclose(
        ko2, quantize_tensor(k, method="e8", bits=2, group_size=64, seed=42), atol=1e-6
    )
    assert torch.allclose(
        vo2, quantize_tensor(v, method="e8", bits=2, group_size=64, seed=43), atol=1e-6
    )
