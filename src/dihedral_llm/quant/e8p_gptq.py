"""Block-8 Hessian-calibrated GPTQ / LDLQ for 2 KiB L1-resident E8P packed weights.

Performs exact block-8 Cholesky error feedback in the RHT-rotated domain:
  H_rot = Q^T H_raw Q,  P = H_rot^{-1} = R^T R  (R upper triangular)
  E_b = (W_b - Q_b) @ R_{bb}^{-1},  W_{>b} -= E_b @ R_{b, >b}

Because the output is a standard `PackedE8Linear(..., codec='e8p')`, GPTQ-calibrated
2-bit and 3-bit checkpoints use the exact same Triton CUDA kernels, VRAM footprint,
safetensors bundle format, and HF ZeroGPU Arena with zero runtime overhead.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .e8_packed import PackedE8Linear, _set_submodule, fold_rmsnorm_into_linears
from .e8_quant import SCALAR_OPT_STEP, _pad_to_multiple, rht_forward, rht_inverse
from .e8p_codec import E8P_REFINE_MULTS, E8P_SCALE, _encode_e8p_bits, _to_signed_int32
from .e8s_codec import (
    E8S_REFINE_MULTS,
    PackedE8SLinear,
    encode_e8s_codes,
    pack_12bit_codes,
    pack_14bit_codes,
)


def rotate_hessian(
    h_raw: torch.Tensor, group_size: int = 64, seed: int = 0
) -> Tuple[torch.Tensor, int]:
    """Compute exact rotated Hessian H_rot = Q^T H_raw Q (symmetrized float32).

    If K is not a multiple of `group_size`, pads H_raw to K_pad x K_pad with an identity
    block on the padded tail so Cholesky stays well-conditioned.
    """
    if h_raw.ndim != 2 or h_raw.shape[0] != h_raw.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got {tuple(h_raw.shape)}")
    k = int(h_raw.shape[0])
    hf = h_raw.float()
    rem = k % group_size
    pad = (group_size - rem) if rem != 0 else 0
    if pad:
        k_pad = k + pad
        hp = torch.eye(k_pad, dtype=torch.float32, device=hf.device)
        hp[:k, :k] = hf
        hf = hp
    # Right-multiply by Q, then left-multiply by Q^T via right-multiply of transpose
    a = rht_forward(hf, block_size=group_size, seed=seed)
    h_rot = rht_forward(a.transpose(0, 1).contiguous(), block_size=group_size, seed=seed).transpose(
        0, 1
    ).contiguous()
    h_rot = 0.5 * (h_rot + h_rot.transpose(0, 1))
    return h_rot, pad


def _preinvert_block8_diag(r_mat: torch.Tensor) -> torch.Tensor:
    """Batch-invert all K/8 diagonal 8x8 upper-triangular blocks of R in one GPU call."""
    k8 = r_mat.shape[0] // 8
    idx = torch.arange(k8, device=r_mat.device)
    r_diag = r_mat.view(k8, 8, k8, 8)[idx, :, idx, :]
    eye8 = torch.eye(8, dtype=r_mat.dtype, device=r_mat.device).expand(k8, 8, 8)
    return torch.linalg.solve_triangular(r_diag, eye8, upper=True)


def compute_gptq_cholesky(h_rot: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """Compute upper-triangular R such that R^T R = (H_rot + lambda * I)^{-1}."""
    orig_dev = h_rot.device
    # MPS lacks aten::cholesky_inverse; compute exact Cholesky on CPU when called on MPS
    hf = h_rot.float().cpu() if orig_dev.type == "mps" else h_rot.float()
    if not torch.isfinite(hf).all():
        hf = torch.nan_to_num(hf, nan=0.0, posinf=0.0, neginf=0.0)
    k = int(hf.shape[0])
    diag_mean = hf.diagonal().mean().clamp_min(1e-8)
    eye = torch.eye(k, dtype=torch.float32, device=hf.device)

    dead = hf.diagonal() <= 0
    if dead.any():
        hf = hf.clone()
        hf[dead, dead] = diag_mean

    damp_schedule = tuple(sorted({float(damp), 0.05, 0.1, 0.25, 0.5, 1.0}))
    for d in damp_schedule:
        if d < damp - 1e-12:
            continue
        hd = hf + (d * diag_mean) * eye
        l_mat, info = torch.linalg.cholesky_ex(hd)
        if int(info.item()) == 0:
            h_inv = torch.cholesky_inverse(l_mat)
            h_inv = 0.5 * (h_inv + h_inv.transpose(0, 1))
            l_inv, info2 = torch.linalg.cholesky_ex(h_inv)
            if int(info2.item()) == 0:
                return l_inv.transpose(0, 1).contiguous().to(orig_dev)

    # Guaranteed safe fallback: diagonal inverse Cholesky
    inv_sqrt = (hf.diagonal().clamp_min(1e-8) + max(damp, 0.01) * diag_mean).rsqrt()
    return torch.diag(inv_sqrt).to(orig_dev)


def _select_group_scale(
    w_group: torch.Tensor, bits: int, refine_scale: bool
) -> torch.Tensor:
    """Choose per-row group scale s_g (N, 1) minimizing MSE on the compensated group slice."""
    n, g = w_group.shape
    rms = w_group.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    s_base = E8P_SCALE[bits] / rms
    if not refine_scale:
        return s_base

    best_s = s_base
    best_mse: Optional[torch.Tensor] = None
    for m in E8P_REFINE_MULTS:
        s_cand = s_base / m
        z8 = (w_group * s_cand).reshape(n, g // 8, 8)
        _, _, q8 = _encode_e8p_bits(z8, bits)
        w_hat = q8.reshape(n, g) / s_cand
        mse = (w_group - w_hat).pow(2).mean(dim=-1, keepdim=True)
        if best_mse is None:
            best_mse = mse
            best_s = s_cand
        else:
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_s = torch.where(better, s_cand, best_s)
    return best_s


def pack_e8p_gptq_weight(
    w: torch.Tensor,
    h_raw: torch.Tensor,
    bits: int = 3,
    group_size: int = 64,
    seed: int = 0,
    damp: float = 0.01,
    refine_scale: bool = True,
    precomputed_h_rot_r: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Tuple[int, int], int, Dict[str, float]]:
    """Quantize and pack a 2D (N, K) linear weight using exact Block-8 GPTQ + E8P.

    Returns (primary_t, aux_t, scales_t, orig_shape, pad, metrics).
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight (N, K), got {tuple(w.shape)}")
    if group_size % 8 != 0:
        raise ValueError(f"group_size must be a multiple of 8, got {group_size}")
    if bits not in E8P_SCALE:
        raise ValueError(f"Unsupported bits={bits}; expected one of {sorted(E8P_SCALE)}")

    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    dev = w.device
    wp, pad = _pad_to_multiple(w.float(), group_size)
    n, k_pad = wp.shape
    w_rot = rht_forward(wp, block_size=group_size, seed=seed).clone()
    w_rot_orig = w_rot.clone()

    if precomputed_h_rot_r is not None:
        h_rot, r_mat, h_pad = precomputed_h_rot_r
    else:
        h_rot, h_pad = rotate_hessian(h_raw.to(device=dev), group_size=group_size, seed=seed)
        r_mat = compute_gptq_cholesky(h_rot, damp=damp)
    if h_pad != pad or h_rot.shape[0] != k_pad:
        raise ValueError(
            f"Hessian dim {tuple(h_raw.shape)} does not match weight in_features={orig_shape[1]}"
        )

    k8 = k_pad // 8
    n_groups = k_pad // group_size
    blocks_per_group = group_size // 8

    primary_dtype = torch.uint16 if bits in (2, 3) else torch.int32
    primary_t = torch.empty((k8, n), dtype=primary_dtype, device=dev)
    aux_t = torch.empty((k8, n), dtype=torch.uint8, device=dev) if bits == 3 else None
    scales_t = torch.empty((n_groups, n), dtype=torch.float16, device=dev)

    r_diag_inv = _preinvert_block8_diag(r_mat)

    # Track exact Hessian-weighted loss proxy (diag(H_rot) * err^2 or full trace)
    q_gptq_full = torch.empty_like(w_rot)
    for g_idx in range(n_groups):
        g0 = g_idx * group_size
        g1 = g0 + group_size
        w_g = w_rot[:, g0:g1].clone()
        s_g_raw = _select_group_scale(w_g, bits=bits, refine_scale=refine_scale)
        deq_fp16 = (1.0 / s_g_raw).to(torch.float16)
        scales_t[g_idx] = deq_fp16.squeeze(-1)
        # Snap error feedback to the exact stored FP16 dequant scale used at inference
        deq_g = deq_fp16.float().clamp_min(1e-7)
        s_g = 1.0 / deq_g

        e_group = torch.empty((n, group_size), dtype=torch.float32, device=dev)
        for b in range(blocks_per_group):
            lb0 = b * 8
            lb1 = lb0 + 8
            j0 = g0 + lb0
            j1 = j0 + 8
            blk8 = j0 // 8

            w_blk = w_g[:, lb0:lb1]
            c1_b, c2_b, q_b = _encode_e8p_bits(w_blk * s_g, bits)
            q_blk = q_b * deq_g
            q_gptq_full[:, j0:j1] = q_blk

            if bits in (2, 3):
                primary_t[blk8] = c1_b.to(torch.uint16)
                if aux_t is not None and c2_b is not None:
                    aux_t[blk8] = c2_b.to(torch.uint8)
            else:
                primary_t[blk8] = c1_b.to(torch.int32)

            err = w_blk - q_blk
            e_b = err @ r_diag_inv[blk8]
            e_group[:, lb0:lb1] = e_b

            if lb1 < group_size:
                w_g[:, lb1:].addmm_(e_b, r_mat[j0:j1, j1:g1], beta=1.0, alpha=-1.0)

        if g1 < k_pad:
            w_rot[:, g1:].addmm_(e_group, r_mat[g0:g1, g1:], beta=1.0, alpha=-1.0)

    # Compare Hessian-weighted output error vs RTN (using same scale heuristic)
    with torch.no_grad():
        # Exact H-error = sum((dw @ H_rot) * dw)
        dw_gptq = q_gptq_full - w_rot_orig
        err_gptq = float(((dw_gptq @ h_rot) * dw_gptq).sum().item())
        w_g_all = w_rot_orig.reshape(n, n_groups, group_size)
        rms_all = w_g_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        s_rtn = E8P_SCALE[bits] / rms_all
        _, _, q_rtn = _encode_e8p_bits((w_g_all * s_rtn).reshape(n, n_groups, blocks_per_group, 8), bits)
        dw_rtn = (q_rtn.reshape(n, n_groups, group_size) / s_rtn).reshape(n, k_pad) - w_rot_orig
        err_rtn = float(((dw_rtn @ h_rot) * dw_rtn).sum().item())

    reduction_pct = (1.0 - err_gptq / max(err_rtn, 1e-18)) * 100.0
    metrics = {
        "h_err_rtn": err_rtn,
        "h_err_gptq": err_gptq,
        "h_err_reduction_pct": round(reduction_pct, 2),
    }
    return primary_t, aux_t, scales_t, orig_shape, pad, metrics


def _select_e8s_group_scale(
    w_group: torch.Tensor, bits: float, refine_scale: bool
) -> torch.Tensor:
    """Choose per-row RMS scale (N, 1) minimizing MSE on the compensated group slice for E8S."""
    n, g = w_group.shape
    rms = w_group.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    if not refine_scale:
        return rms
    best_sc = rms
    best_mse: Optional[torch.Tensor] = None
    for m in E8S_REFINE_MULTS:
        cand_sc = rms * m
        z8 = (w_group / cand_sc).reshape(n, g // 8, 8)
        _, q8 = encode_e8s_codes(z8, bits=bits)
        w_hat = q8.reshape(n, g) * cand_sc
        mse = (w_group - w_hat).pow(2).mean(dim=-1, keepdim=True)
        if best_mse is None:
            best_mse = mse
            best_sc = cand_sc
        else:
            better = mse < best_mse
            best_mse = torch.where(better, mse, best_mse)
            best_sc = torch.where(better, cand_sc, best_sc)
    return best_sc


def pack_e8s_gptq_weight(
    w: torch.Tensor,
    h_raw: torch.Tensor,
    bits: float = 1.5,
    group_size: int = 64,
    seed: int = 0,
    damp: float = 0.01,
    refine_scale: bool = True,
    precomputed_h_rot_r: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int], int, Dict[str, float]]:
    """Quantize and bit-pack a 2D (N, K) weight using exact Block-8 GPTQ + Pass 4 E8S (1.5b/1.75b)."""
    b = round(float(bits), 2)
    if b not in (1.5, 1.75):
        raise ValueError(f"Unsupported E8S bits={bits}; expected 1.5 or 1.75")
    if group_size % 32 != 0:
        raise ValueError(f"group_size must be a multiple of 32 for E8S packing, got {group_size}")

    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    dev = w.device
    wp, pad = _pad_to_multiple(w.float(), group_size)
    n, k_pad = wp.shape
    w_rot = rht_forward(wp, block_size=group_size, seed=seed).clone()
    w_rot_orig = w_rot.clone()

    if precomputed_h_rot_r is not None:
        h_rot, r_mat, h_pad = precomputed_h_rot_r
    else:
        h_rot, h_pad = rotate_hessian(h_raw.to(device=dev), group_size=group_size, seed=seed)
        r_mat = compute_gptq_cholesky(h_rot, damp=damp)
    if h_pad != pad or h_rot.shape[0] != k_pad:
        raise ValueError(f"Hessian dim {tuple(h_raw.shape)} mismatch for in_features={orig_shape[1]}")

    k8 = k_pad // 8
    n_groups = k_pad // group_size
    blocks_per_group = group_size // 8
    codes_t = torch.empty((k8, n), dtype=torch.int32, device=dev)
    scales_t = torch.empty((n_groups, n), dtype=torch.float16, device=dev)
    r_diag_inv = _preinvert_block8_diag(r_mat)
    q_gptq_full = torch.empty_like(w_rot)

    for g_idx in range(n_groups):
        g0 = g_idx * group_size
        g1 = g0 + group_size
        w_g = w_rot[:, g0:g1].clone()
        sc_g_raw = _select_e8s_group_scale(w_g, bits=b, refine_scale=refine_scale)
        sc_fp16 = sc_g_raw.to(torch.float16)
        scales_t[g_idx] = sc_fp16.squeeze(-1)
        sc_g = sc_fp16.float().clamp_min(1e-7)

        e_group = torch.empty((n, group_size), dtype=torch.float32, device=dev)
        for blk in range(blocks_per_group):
            lb0 = blk * 8
            lb1 = lb0 + 8
            j0 = g0 + lb0
            j1 = j0 + 8
            blk8 = j0 // 8

            w_blk = w_g[:, lb0:lb1]
            c_b, q_b = encode_e8s_codes(w_blk / sc_g, bits=b)
            q_blk = q_b * sc_g
            q_gptq_full[:, j0:j1] = q_blk
            codes_t[blk8] = c_b

            err = w_blk - q_blk
            e_b = err @ r_diag_inv[blk8]
            e_group[:, lb0:lb1] = e_b

            if lb1 < group_size:
                w_g[:, lb1:].addmm_(e_b, r_mat[j0:j1, j1:g1], beta=1.0, alpha=-1.0)

        if g1 < k_pad:
            w_rot[:, g1:].addmm_(e_group, r_mat[g0:g1, g1:], beta=1.0, alpha=-1.0)

    packed_u8 = pack_12bit_codes(codes_t) if b == 1.5 else pack_14bit_codes(codes_t)

    with torch.no_grad():
        dw_gptq = q_gptq_full - w_rot_orig
        err_gptq = float(((dw_gptq @ h_rot) * dw_gptq).sum().item())
        w_g_all = w_rot_orig.reshape(n, n_groups, group_size)
        rms_all = w_g_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        _, q_rtn = encode_e8s_codes((w_g_all / rms_all).reshape(n, n_groups, blocks_per_group, 8), bits=b)
        dw_rtn = (q_rtn.reshape(n, n_groups, group_size) * rms_all).reshape(n, k_pad) - w_rot_orig
        err_rtn = float(((dw_rtn @ h_rot) * dw_rtn).sum().item())

    reduction_pct = (1.0 - err_gptq / max(err_rtn, 1e-18)) * 100.0
    metrics = {
        "h_err_rtn": err_rtn,
        "h_err_gptq": err_gptq,
        "h_err_reduction_pct": round(reduction_pct, 2),
    }
    return packed_u8, scales_t, orig_shape, pad, metrics


def quantize_weight_gptq_control(
    w: torch.Tensor,
    h_raw: torch.Tensor,
    method: str = "rot_scalar",
    bits: float = 2.0,
    group_size: int = 64,
    seed: int = 0,
    damp: float = 0.01,
    precomputed_h_rot_r: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact matched Block-8 GPTQ control (RHT-scalar or RHT-BitNet 1.585b) using identical H_rot & R."""
    orig_shape = (int(w.shape[0]), int(w.shape[1]))
    dev = w.device
    wp, pad = _pad_to_multiple(w.float(), group_size)
    n, k_pad = wp.shape
    w_rot = rht_forward(wp, block_size=group_size, seed=seed).clone()
    w_rot_orig = w_rot.clone()

    if precomputed_h_rot_r is not None:
        h_rot, r_mat, _ = precomputed_h_rot_r
    else:
        h_rot, _ = rotate_hessian(h_raw.to(device=dev), group_size=group_size, seed=seed)
        r_mat = compute_gptq_cholesky(h_rot, damp=damp)

    n_groups = k_pad // group_size
    blocks_per_group = group_size // 8
    r_diag_inv = _preinvert_block8_diag(r_mat)
    q_gptq_full = torch.empty_like(w_rot)

    def _q_blk(w_blk: torch.Tensor, rms_g: torch.Tensor) -> torch.Tensor:
        yn = w_blk / rms_g
        if method == "rht_bitnet":
            qn = torch.where(yn.abs() < 0.612003, torch.zeros_like(yn), yn.sign() * 1.224006)
            return qn * rms_g
        b_int = int(round(bits))
        step = SCALAR_OPT_STEP[b_int]
        qmax = (1 << (b_int - 1)) - 1
        # Symmetric mid-riser for 2-bit/3-bit/4-bit matching quantize_scalar_rtn
        half_lvl = float(1 << b_int) * 0.5
        idx = torch.floor(yn / step + half_lvl).clamp(0, (1 << b_int) - 1)
        qn = (idx - half_lvl + 0.5) * step
        return qn * rms_g

    for g_idx in range(n_groups):
        g0 = g_idx * group_size
        g1 = g0 + group_size
        w_g = w_rot[:, g0:g1].clone()
        rms_g = w_g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        e_group = torch.empty((n, group_size), dtype=torch.float32, device=dev)
        for blk in range(blocks_per_group):
            lb0 = blk * 8
            lb1 = lb0 + 8
            j0 = g0 + lb0
            j1 = j0 + 8
            w_blk = w_g[:, lb0:lb1]
            q_blk = _q_blk(w_blk, rms_g)
            q_gptq_full[:, j0:j1] = q_blk
            err = w_blk - q_blk
            e_b = err @ r_diag_inv[j0 // 8]
            e_group[:, lb0:lb1] = e_b
            if lb1 < group_size:
                w_g[:, lb1:].addmm_(e_b, r_mat[j0:j1, j1:g1], beta=1.0, alpha=-1.0)
        if g1 < k_pad:
            w_rot[:, g1:].addmm_(e_group, r_mat[g0:g1, g1:], beta=1.0, alpha=-1.0)

    dw = q_gptq_full - w_rot_orig
    err_gptq = float(((dw @ h_rot) * dw).sum().item())
    w_hat = rht_inverse(q_gptq_full, block_size=group_size, seed=seed)
    if pad:
        w_hat = w_hat[..., :-pad]
    return w_hat.reshape(orig_shape).to(w.dtype), {"h_err_gptq": err_gptq}


def pack_linear_e8s_gptq(
    linear: nn.Linear,
    h_raw: torch.Tensor,
    bits: float = 1.5,
    group_size: int = 64,
    seed: int = 0,
    damp: float = 0.01,
    refine_scale: bool = True,
    target_device: Optional[torch.device] = None,
    precomputed_h_rot_r: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> Tuple[PackedE8SLinear, Dict[str, float]]:
    """Replace an nn.Linear with a GPTQ-calibrated sub-2-bit PackedE8SLinear."""
    dev = target_device if target_device is not None else linear.weight.device
    with torch.no_grad():
        w_src = linear.weight.data.to(device=dev)
        packed_u8, scales_t, (n, k), pad, metrics = pack_e8s_gptq_weight(
            w_src,
            h_raw.to(device=dev),
            bits=bits,
            group_size=group_size,
            seed=seed,
            damp=damp,
            refine_scale=refine_scale,
            precomputed_h_rot_r=precomputed_h_rot_r,
        )
        mod = PackedE8SLinear(
            in_features=k,
            out_features=n,
            bits=bits,
            group_size=group_size,
            seed=seed,
            pad=pad,
            has_bias=linear.bias is not None,
        )
        mod.packed_weight = packed_u8.to(device=dev)
        mod.scales = scales_t.to(device=dev)
        if linear.bias is not None:
            mod.bias = nn.Parameter(
                linear.bias.detach().to(device=dev, dtype=torch.float16), requires_grad=False
            )
    return mod, metrics


def pack_linear_e8p_gptq(
    linear: nn.Linear,
    h_raw: torch.Tensor,
    bits: int = 3,
    group_size: int = 64,
    seed: int = 0,
    damp: float = 0.01,
    refine_scale: bool = True,
    target_device: Optional[torch.device] = None,
    precomputed_h_rot_r: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> Tuple[PackedE8Linear, Dict[str, float]]:
    """Replace an nn.Linear with a GPTQ-calibrated PackedE8Linear (codec='e8p')."""
    dev = target_device if target_device is not None else linear.weight.device
    with torch.no_grad():
        w_src = linear.weight.data.to(device=dev)
        primary_t, aux_t, scales_t, _, pad, metrics = pack_e8p_gptq_weight(
            w_src,
            h_raw.to(device=dev),
            bits=bits,
            group_size=group_size,
            seed=seed,
            damp=damp,
            refine_scale=refine_scale,
            precomputed_h_rot_r=precomputed_h_rot_r,
        )
        bias = linear.bias.data.to(device=dev) if linear.bias is not None else None
    mod = PackedE8Linear(
        in_features=linear.in_features,
        out_features=linear.out_features,
        packed_weight=primary_t,
        packed_aux=aux_t,
        scales=scales_t,
        bits=bits,
        group_size=group_size,
        seed=seed,
        pad=pad,
        bias=bias,
        codec="e8p",
    )
    return mod, metrics


def _find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Could not locate decoder layers on model type {type(model).__name__}")


def _embed_and_norm_modules(model: nn.Module) -> List[nn.Module]:
    mods: List[nn.Module] = []
    if hasattr(model, "model"):
        inner = model.model
        for attr in ("embed_tokens", "rotary_emb", "norm"):
            if hasattr(inner, attr) and getattr(inner, attr) is not None:
                mods.append(getattr(inner, attr))
    elif hasattr(model, "transformer"):
        inner = model.transformer
        for attr in ("wte", "wpe", "drop", "ln_f"):
            if hasattr(inner, attr) and getattr(inner, attr) is not None:
                mods.append(getattr(inner, attr))
    return mods


def calibrate_and_pack_model_e8p_gptq(
    model: nn.Module,
    calib_input_ids: Sequence[torch.Tensor],
    bits: float = 3,
    group_size: int = 64,
    seed: int = 42,
    damp: float = 0.01,
    refine_scale: bool = True,
    exclude: Sequence[str] = ("lm_head",),
    target_device: Optional[torch.device] = None,
    verbose: bool = True,
    codec: str = "e8p",
    fuse_projections: bool = False,
    offload_packed_during_calib: bool = False,
    auto_damp: bool = True,
    fold_rmsnorm: bool = True,
) -> Dict[str, Any]:
    """Sequentially calibrate and pack all eligible decoder nn.Linear layers via Block-8 GPTQ + E8P.

    Memory-efficient: streams one decoder layer onto `target_device` at a time, deduplicates
    shared input Hessians (q/k/v share 1 Hessian; gate/up share 1 Hessian), and updates
    calibration hidden states through each quantized layer before calibrating the next.
    """
    was_training = model.training
    model.eval()
    folded_norms = fold_rmsnorm_into_linears(model) if fold_rmsnorm else []
    work_dev = target_device if target_device is not None else next(model.parameters()).device
    cpu_dev = torch.device("cpu")
    layers = _find_decoder_layers(model)
    exclude_set = set(exclude)

    # Pre-index eligible global linear IDs to match pack_model_linear_weights seed convention
    global_idx_map: Dict[str, int] = {}
    for g_idx, (full_name, mod) in enumerate(model.named_modules()):
        if isinstance(mod, nn.Linear):
            global_idx_map[full_name] = g_idx

    # Determine dotted prefix for decoder layers (e.g., "model.layers")
    layers_prefix = "model.layers"
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers_prefix = "transformer.h"

    # Step 1: Catch exact inputs/kwargs entering layers[0] via temporary wrapper
    captured_inputs: List[torch.Tensor] = []
    captured_kwargs: List[Dict[str, Any]] = []

    class _Catcher(nn.Module):
        def __init__(self, wrapped: nn.Module) -> None:
            super().__init__()
            self.wrapped = wrapped

        def __getattr__(self, name: str) -> Any:
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.wrapped, name)

        def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            captured_inputs.append(hidden_states.detach().cpu())
            kw_cpu: Dict[str, Any] = {}
            for k, v in kwargs.items():
                if k in ("past_key_value", "past_key_values"):
                    continue
                if torch.is_tensor(v):
                    kw_cpu[k] = v.detach().cpu()
                elif isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
                    kw_cpu[k] = tuple(t.detach().cpu() for t in v)
                else:
                    kw_cpu[k] = v
            captured_kwargs.append(kw_cpu)
            raise _StopCatch()

    class _StopCatch(Exception):
        pass

    embed_mods = _embed_and_norm_modules(model)
    for m in embed_mods:
        m.to(work_dev)
    orig_layer0 = layers[0].to(work_dev)
    layers[0] = _Catcher(orig_layer0)
    try:
        with torch.no_grad():
            for ids in calib_input_ids:
                try:
                    model(input_ids=ids.to(work_dev), use_cache=False)
                except _StopCatch:
                    pass
    finally:
        layers[0] = orig_layer0.to(cpu_dev)

    if not captured_inputs:
        raise RuntimeError("No calibration inputs captured entering layer 0.")

    def _move_kwargs(kw: Dict[str, Any], dev: torch.device) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in kw.items():
            if torch.is_tensor(v):
                out[k] = v.to(dev)
            elif isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
                out[k] = tuple(t.to(dev) for t in v)
            else:
                out[k] = v
        return out

    # Step 2: Sequentially calibrate, quantize, and propagate hidden states layer-by-layer
    t_total = time.perf_counter()
    fp16_bytes = 0
    packed_bytes = 0
    n_params = 0
    n_layers_quant = 0
    sum_err_rtn = 0.0
    sum_err_gptq = 0.0
    nonfinite_tokens_skipped = 0
    max_effective_damp = float(damp)

    for l_idx in range(len(layers)):
        t_layer = time.perf_counter()
        layer = layers[l_idx].to(work_dev)
        linears: List[Tuple[str, str, nn.Linear]] = []
        for sub_name, sub_mod in layer.named_modules():
            if not isinstance(sub_mod, nn.Linear):
                continue
            leaf = sub_name.rsplit(".", 1)[-1]
            full_name = f"{layers_prefix}.{l_idx}.{sub_name}"
            if full_name in exclude_set or sub_name in exclude_set or leaf in exclude_set:
                continue
            linears.append((sub_name, full_name, sub_mod))

        # Group known shared-input projections explicitly (avoids CUDA data_ptr recycling aliasing)
        def _hessian_group_key(mod_name: str) -> str:
            leaf = mod_name.rsplit(".", 1)[-1]
            if leaf in ("q_proj", "k_proj", "v_proj"):
                return "attn_qkv"
            if leaf in ("gate_proj", "up_proj"):
                return "mlp_gate_up"
            return mod_name

        hess_by_key: Dict[str, torch.Tensor] = {}
        count_by_key: Dict[str, int] = {}
        name_to_key: Dict[str, str] = {sub_name: _hessian_group_key(sub_name) for sub_name, _, _ in linears}
        key_uses_left: Dict[str, int] = {}
        for k_grp in name_to_key.values():
            key_uses_left[k_grp] = key_uses_left.get(k_grp, 0) + 1
        seen_this_pass: set[str] = set()
        handles = []

        def _make_hook(mod_name: str):
            key = name_to_key[mod_name]

            def _hook(_mod: nn.Module, inp: Tuple[Any, ...], _out: Any) -> None:
                if key in seen_this_pass:
                    return
                x = inp[0]
                if not torch.is_tensor(x):
                    return
                seen_this_pass.add(key)
                xf = x.detach().reshape(-1, x.shape[-1]).float()
                finite_rows = torch.isfinite(xf).all(dim=-1)
                if not bool(finite_rows.all().item()):
                    nonlocal nonfinite_tokens_skipped
                    bad_n = int((~finite_rows).sum().item())
                    nonfinite_tokens_skipped += bad_n
                    xf = xf[finite_rows]
                    if xf.shape[0] == 0:
                        return
                n_tok = int(xf.shape[0])
                gram = xf.transpose(0, 1) @ xf
                prev = hess_by_key.get(key)
                if prev is None:
                    hess_by_key[key] = gram
                    count_by_key[key] = n_tok
                else:
                    prev.add_(gram)
                    count_by_key[key] += n_tok

            return _hook

        for sub_name, _, sub_mod in linears:
            handles.append(sub_mod.register_forward_hook(_make_hook(sub_name)))

        with torch.no_grad():
            for h_in, kw in zip(captured_inputs, captured_kwargs):
                seen_this_pass.clear()
                _ = layer(h_in.to(work_dev), **_move_kwargs(kw, work_dev))

        for h in handles:
            h.remove()

        # Normalize accumulated Hessians
        for key in list(hess_by_key.keys()):
            hess_by_key[key].div_(max(count_by_key[key], 1))

        # Quantize each linear layer in-place with Block-8 GPTQ + E8P / E8S / Control
        # Share RHT seed + precomputed (H_rot, R) across sibling QKV and Gate/Up groups (~40% faster + fuseable!)
        layer_rtn = 0.0
        layer_gptq = 0.0
        shared_group_seed: Dict[str, int] = {}
        shared_h_rot_r: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]] = {}
        for sub_name, full_name, sub_mod in linears:
            n_el = sub_mod.weight.numel()
            n_params += n_el
            fp16_bytes += n_el * 2 + (sub_mod.bias.numel() * 2 if sub_mod.bias is not None else 0)

            h_key = name_to_key.get(sub_name)
            h_raw = hess_by_key[h_key] if (h_key is not None and h_key in hess_by_key) else torch.eye(
                sub_mod.in_features, dtype=torch.float32, device=work_dev
            )
            eff_damp = float(damp)
            if auto_damp and h_key is not None and h_key in count_by_key:
                tk_ratio = float(count_by_key[h_key]) / max(float(sub_mod.in_features), 1.0)
                if tk_ratio < 2.0:
                    eff_damp = max(eff_damp, 0.10)
                elif tk_ratio < 4.0:
                    eff_damp = max(eff_damp, 0.05)
            if eff_damp > max_effective_damp:
                max_effective_damp = eff_damp
            if h_key is not None:
                g_seed = shared_group_seed.setdefault(h_key, seed + global_idx_map.get(full_name, l_idx * 16))
                if h_key not in shared_h_rot_r:
                    h_rot_c, h_pad_c = rotate_hessian(h_raw.to(device=work_dev), group_size=group_size, seed=g_seed)
                    r_mat_c = compute_gptq_cholesky(h_rot_c, damp=eff_damp)
                    shared_h_rot_r[h_key] = (h_rot_c, r_mat_c, h_pad_c)
                pre_hr = shared_h_rot_r[h_key]
            else:
                g_seed = seed + global_idx_map.get(full_name, l_idx * 16)
                pre_hr = None

            if codec == "e8p":
                packed_mod, metrics = pack_linear_e8p_gptq(
                    sub_mod,
                    h_raw,
                    bits=int(bits),
                    group_size=group_size,
                    seed=g_seed,
                    damp=eff_damp,
                    refine_scale=refine_scale,
                    target_device=work_dev,
                    precomputed_h_rot_r=pre_hr,
                )
                packed_bytes += packed_mod.memory_bytes(include_bias=True)
                _set_submodule(layer, sub_name, packed_mod)
            elif codec == "e8s":
                packed_mod, metrics = pack_linear_e8s_gptq(
                    sub_mod,
                    h_raw,
                    bits=float(bits),
                    group_size=group_size,
                    seed=g_seed,
                    damp=eff_damp,
                    refine_scale=refine_scale,
                    target_device=work_dev,
                    precomputed_h_rot_r=pre_hr,
                )
                packed_bytes += packed_mod.memory_bytes(include_bias=True)
                _set_submodule(layer, sub_name, packed_mod)
            elif codec in ("rot_scalar", "rht_bitnet"):
                w_hat, metrics = quantize_weight_gptq_control(
                    sub_mod.weight.data.to(device=work_dev),
                    h_raw,
                    method=codec,
                    bits=float(bits),
                    group_size=group_size,
                    seed=g_seed,
                    damp=eff_damp,
                    precomputed_h_rot_r=pre_hr,
                )
                sub_mod.weight.data.copy_(w_hat.to(sub_mod.weight.dtype))
                eff_b = 1.585 if codec == "rht_bitnet" else float(bits)
                packed_bytes += int(n_el * (eff_b + 16.0 / group_size) / 8.0)
                metrics.setdefault("h_err_rtn", metrics["h_err_gptq"])
            else:
                raise ValueError(f"Unsupported GPTQ codec={codec!r}; expected 'e8p', 'e8s', 'rot_scalar', or 'rht_bitnet'")

            layer_rtn += metrics["h_err_rtn"]
            layer_gptq += metrics["h_err_gptq"]
            n_layers_quant += 1

            if h_key is not None and h_key in key_uses_left:
                key_uses_left[h_key] -= 1
                if key_uses_left[h_key] <= 0:
                    hess_by_key.pop(h_key, None)
                    shared_h_rot_r.pop(h_key, None)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        sum_err_rtn += layer_rtn
        sum_err_gptq += layer_gptq

        # Re-run quantized layer to produce calibrated inputs for layer l_idx + 1
        next_inputs: List[torch.Tensor] = []
        with torch.no_grad():
            for h_in, kw in zip(captured_inputs, captured_kwargs):
                out = layer(h_in.to(work_dev), **_move_kwargs(kw, work_dev))
                h_out = out[0] if isinstance(out, tuple) else out
                next_inputs.append(h_out.detach().cpu())
        captured_inputs = next_inputs

        del hess_by_key, count_by_key, seen_this_pass, name_to_key, key_uses_left, shared_h_rot_r
        if target_device is None or offload_packed_during_calib:
            layers[l_idx] = layer.to(cpu_dev) if offload_packed_during_calib else layer
        else:
            layers[l_idx] = layer.to(work_dev)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if verbose:
            red = (1.0 - layer_gptq / max(layer_rtn, 1e-18)) * 100.0
            print(
                f"  GPTQ-{codec.upper()} {bits}b layer {l_idx + 1}/{len(layers)}: "
                f"H-err {red:+.1f}% vs RTN ({time.perf_counter() - t_layer:.1f}s)",
                flush=True,
            )

    if target_device is not None:
        model.to(work_dev)

    fusion_stats: Dict[str, float] = {}
    if fuse_projections and codec == "e8p":
        from .e8_fused import fuse_packed_transformer_projections

        fusion_stats = fuse_packed_transformer_projections(model)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if was_training:
        model.train()

    fp16_mb = fp16_bytes / (1024.0 * 1024.0)
    packed_mb = packed_bytes / (1024.0 * 1024.0)
    total_red = (1.0 - sum_err_gptq / max(sum_err_rtn, 1e-18)) * 100.0
    out_summary: Dict[str, Any] = {
        "codec": codec,
        "bits": float(bits),
        "n_layers": float(n_layers_quant),
        "n_params": float(n_params),
        "fp16_mb": round(fp16_mb, 2),
        "packed_mb": round(packed_mb, 2),
        "compression_ratio": round(fp16_bytes / max(packed_bytes, 1), 3),
        "effective_bpp": round(8.0 * packed_bytes / max(n_params, 1), 3),
        "h_err_reduction_pct": round(total_red, 2),
        "max_effective_damp": round(max_effective_damp, 4),
        "nonfinite_tokens_skipped": int(nonfinite_tokens_skipped),
        "folded_norms": int(len(folded_norms)),
        "elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    out_summary.update(fusion_stats)
    return out_summary
