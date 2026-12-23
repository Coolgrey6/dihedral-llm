"""Differentiable geometry modules: quantization, bias, clock, fold, graph."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dihedral_llm.geometry.clock import clock_coupling, fold_weights, mean_coupling
from dihedral_llm.geometry.constants import C_PHI, CLOCK_PERIOD, PHI
from dihedral_llm.geometry.e8 import cached_adjacency, cached_gram, cached_roots
from dihedral_llm.geometry.green import cached_green_labels
from dihedral_llm.geometry.icosians import cached_projection
from dihedral_llm.geometry.ladder import (
    WINDOW_AXES,
    cell600_graph,
    coordinate_charge,
    crossing_mask,
    hinge_features,
    phonon_projectors,
    same_sign_adjacencies,
)

from .config import DihedralConfig


class GeometryBuffers:
    """Frozen E₈ / shell / Green / clock tensors.

    This is a plain holder, not an nn.Module. Layers share one instance owned
    by the parent model, which registers the tensors as buffers once. That
    avoids Hugging Face save errors from duplicated shared tensors.
    """

    def __init__(self) -> None:
        roots = torch.tensor(np.array(cached_roots()), dtype=torch.float32)
        gram = torch.tensor(np.array(cached_gram()), dtype=torch.float32)
        adj = torch.tensor(np.array(cached_adjacency()), dtype=torch.float32)
        coords, shell, _ = cached_projection()
        potential, parity = cached_green_labels()
        self.roots = roots
        self.gram = gram
        self.adjacency = adj
        self.icosian = torch.tensor(np.array(coords), dtype=torch.float32)
        self.shell = torch.tensor(np.array(shell), dtype=torch.long)
        self.green = torch.tensor(np.array(potential), dtype=torch.float32)
        self.parity = torch.tensor(np.array(parity), dtype=torch.float32)
        deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        self.adjacency_norm = adj / deg
        self.clock_coupling = torch.tensor([clock_coupling(n) for n in range(14)], dtype=torch.float32)
        self.fold_weights = torch.stack(
            [torch.tensor(fold_weights(n), dtype=torch.float32) for n in range(14)],
            dim=0,
        )
        self.mean_coupling = float(mean_coupling())

    def items(self):
        return {
            "roots": self.roots,
            "gram": self.gram,
            "adjacency": self.adjacency,
            "icosian": self.icosian,
            "shell": self.shell,
            "green": self.green,
            "parity": self.parity,
            "adjacency_norm": self.adjacency_norm,
            "clock_coupling": self.clock_coupling,
            "fold_weights": self.fold_weights,
        }

    def to(self, device):
        for name, tensor in self.items().items():
            setattr(self, name, tensor.to(device))
        return self


def pairwise_sq_dists(z: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    """z: (..., 8), roots: (240, 8) → (..., 240)."""
    # ||z||^2 - 2 z·r + ||r||^2, and ||r||^2 = 2 for every root.
    z2 = (z * z).sum(dim=-1, keepdim=True)
    dots = z @ roots.T
    return z2 - 2.0 * dots + 2.0


class SoftE8Quantizer(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.temperature = config.quant_temperature
        self.mix = config.quant_mix
        self.ste = config.ste
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.up = nn.Linear(8, config.d_model, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)

    def assign(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = pairwise_sq_dists(z, self.geom.roots)
        tau = max(float(self.temperature), 1e-4)
        weights = F.softmax(-dist / tau, dim=-1)
        z_hat = weights @ self.geom.roots
        hard = dist.argmin(dim=-1)
        return z_hat, weights, hard

    def forward(self, hidden: torch.Tensor, step: int, use_fold: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.down(hidden)
        z_hat, _, hard = self.assign(z)
        mixed = z + self.mix * (z_hat - z)
        if self.ste:
            mixed = z + (mixed - z).detach()
        if use_fold:
            mixed = mixed * self.geom.fold_weights[step % 14]
        update = self.up(mixed)
        return hidden + self.residual_scale * update, hard


class GeometricAttentionBias(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.n_heads = config.n_heads
        self.q_proj = nn.Linear(config.d_model, 8, bias=False)
        self.k_proj = nn.Linear(config.d_model, 8, bias=False)
        scale = config.geom_bias_scale
        self.gamma_ip = nn.Parameter(torch.full((config.n_heads,), scale))
        self.gamma_shell = nn.Parameter(torch.full((config.n_heads,), 0.5 * scale))
        self.gamma_parity = nn.Parameter(torch.full((config.n_heads,), 0.5 * scale))
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)

    def _soft_labels(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = pairwise_sq_dists(z, self.geom.roots)
        weights = F.softmax(-dist / 0.25, dim=-1)
        # Soft expected shell / parity / root embedding.
        root = weights @ self.geom.roots
        shell = weights @ self.geom.shell.float()
        parity = weights @ self.geom.parity
        return root, shell, parity

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return bias of shape (B, H, T, T)."""
        q8 = self.q_proj(hidden)
        k8 = self.k_proj(hidden)
        q_root, q_shell, q_parity = self._soft_labels(q8)
        k_root, k_shell, k_parity = self._soft_labels(k8)
        # Inner-product bias from soft roots, normalized by ||r||^2 = 2.
        ip = torch.matmul(q_root, k_root.transpose(-1, -2)) / 2.0
        shell = 1.0 - (q_shell.unsqueeze(-1) - k_shell.unsqueeze(-2)).abs()
        parity = q_parity.unsqueeze(-1) * k_parity.unsqueeze(-2)
        # (B, T, T) → (B, H, T, T)
        ip = ip.unsqueeze(1)
        shell = shell.unsqueeze(1)
        parity = parity.unsqueeze(1)
        bias = (
            self.gamma_ip.view(1, -1, 1, 1) * ip
            + self.gamma_shell.view(1, -1, 1, 1) * shell
            + self.gamma_parity.view(1, -1, 1, 1) * parity
        )
        return bias


class ClockGate(nn.Module):
    def __init__(
        self,
        config: DihedralConfig,
        geom: GeometryBuffers,
        ladder: Optional["LadderBuffers"] = None,
    ) -> None:
        super().__init__()
        self.geom = geom
        self.ladder = ladder
        self.scale = config.clock_gate_scale
        self.use_wave = bool(ladder is not None and config.ladder_enabled("use_wave_clock"))

    def multiplier(self, step: int) -> torch.Tensor:
        if self.use_wave and self.ladder is not None:
            kappa = self.ladder.wave_coupling[step % 14]
            mean = self.ladder.wave_mean_coupling
        else:
            kappa = self.geom.clock_coupling[step % 14]
            mean = self.geom.mean_coupling
        return 1.0 + self.scale * (kappa - mean)


class ParityGate(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.scale = config.parity_gate_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(3, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        z = self.down(hidden)
        dist = pairwise_sq_dists(z, self.geom.roots)
        idx = dist.argmin(dim=-1)
        feats = torch.stack(
            [
                self.geom.parity[idx],
                self.geom.shell[idx].float() * 2.0 - 1.0,
                self.geom.green[idx],
            ],
            dim=-1,
        )
        gate = torch.tanh(self.gate(feats))
        return hidden * (1.0 + self.scale * gate)


class GraphMessagePassing(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.scale = config.graph_mp_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.value = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: (B, T, D)
        bsz, seq, dim = hidden.shape
        z = self.down(hidden)
        dist = pairwise_sq_dists(z, self.geom.roots)
        idx = dist.argmin(dim=-1)  # (B, T)
        values = self.value(hidden)
        # Pool tokens onto 240 roots.
        pooled = values.new_zeros(bsz, 240, dim)
        counts = values.new_zeros(bsz, 240, 1)
        ones = values.new_ones(bsz, seq, 1)
        pooled.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, dim), values)
        counts.scatter_add_(1, idx.unsqueeze(-1), ones)
        pooled = pooled / counts.clamp_min(1.0)
        mixed = torch.matmul(self.geom.adjacency_norm.to(pooled.dtype), pooled)
        gathered = torch.gather(mixed, 1, idx.unsqueeze(-1).expand(-1, -1, dim))
        return hidden + self.scale * self.out(gathered)


class QuatNonlinearity(nn.Module):
    """Optional bounded quaternion residual on the 4-D projection of hidden states."""

    def __init__(self, config: DihedralConfig) -> None:
        super().__init__()
        self.down = nn.Linear(config.d_model, 4, bias=False)
        self.up = nn.Linear(4, config.d_model, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.05))
        c = torch.tensor(C_PHI, dtype=torch.float32)
        self.register_buffer("c_phi", c, persistent=True)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        q = self.down(hidden)
        w, x, y, z = q.unbind(dim=-1)
        sq = torch.stack(
            [w * w - x * x - y * y - z * z, 2 * w * x, 2 * w * y, 2 * w * z],
            dim=-1,
        )
        stepped = sq + self.c_phi
        # Bound the update: the raw map is expansive outside radius φ.
        stepped = stepped / stepped.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return hidden + self.scale * self.up(stepped)


def residual_auxiliary_loss(parity_ids: torch.Tensor, step: int, geom: GeometryBuffers) -> torch.Tensor:
    """Penalize same Green sign on consecutive tokens, weighted by clock coupling."""
    signs = geom.parity[parity_ids]
    same = (signs[:, 1:] * signs[:, :-1] > 0).float()
    weight = geom.clock_coupling[step % 14]
    return weight * same.mean()


def _normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    deg = adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return adj / deg


class LadderBuffers:
    """Frozen later-ladder tensors for Model B. Plain holder, not an nn.Module."""

    def __init__(self, clock_base: float = PHI, wave_amplitude: float = 3.0) -> None:
        roots = cached_roots()
        chi = coordinate_charge(roots)
        crossings = crossing_mask()
        _, labels = cached_green_labels()
        same, plus, minus = same_sign_adjacencies(labels)
        hinges = hinge_features()
        cell = cell600_graph()
        proj = phonon_projectors()
        wave_d = []
        wave_k = []
        for n in range(CLOCK_PERIOD):
            dim = 4.0 + float(wave_amplitude) * math.sin(2.0 * math.pi * n / CLOCK_PERIOD)
            wave_d.append(dim)
            wave_k.append(float(clock_base ** (-abs(dim - 4.0))))
        self.chi = torch.tensor(chi, dtype=torch.float32)
        self.crossing = torch.tensor(crossings.astype(np.float32))
        self.same_sign = torch.tensor(same, dtype=torch.float32)
        self.adj_plus = torch.tensor(plus, dtype=torch.float32)
        self.adj_minus = torch.tensor(minus, dtype=torch.float32)
        self.adj_plus_norm = _normalize_adj(self.adj_plus)
        self.adj_minus_norm = _normalize_adj(self.adj_minus)
        self.partner = torch.tensor(hinges["partner"], dtype=torch.long)
        self.curvature = torch.tensor(hinges["curvature"], dtype=torch.float32)
        self.voltage = torch.tensor(hinges["voltage"], dtype=torch.float32)
        self.cell_adj = torch.tensor(cell["adjacency"], dtype=torch.float32)
        self.cell_adj_norm = _normalize_adj(self.cell_adj)
        self.cell_labels = torch.tensor(cell["labels"], dtype=torch.float32)
        self.cell_vertex = torch.tensor(cell["vertex_of_root"], dtype=torch.long)
        self.cell_minority = torch.tensor(cell["minority"], dtype=torch.float32)
        self.p_parallel = torch.tensor(proj["p_parallel"], dtype=torch.float32)
        self.p_perp = torch.tensor(proj["p_perp"], dtype=torch.float32)
        self.wave_coupling = torch.tensor(wave_k, dtype=torch.float32)
        self.wave_mean_coupling = float(np.mean(wave_k))
        cycle = torch.arange(8)
        a, b, c, d = WINDOW_AXES
        cycle[b], cycle[c], cycle[d], cycle[a] = a, b, c, d
        self.cycle_axes = cycle
        clock_k = [clock_coupling(n, base=clock_base) for n in range(CLOCK_PERIOD)]
        mean_k = float(np.mean(clock_k))
        self.clock_rope_scale = torch.tensor(
            [k / max(mean_k, 1e-6) for k in clock_k],
            dtype=torch.float32,
        )

    def items(self):
        return {
            "chi": self.chi,
            "crossing": self.crossing,
            "same_sign": self.same_sign,
            "adj_plus": self.adj_plus,
            "adj_minus": self.adj_minus,
            "adj_plus_norm": self.adj_plus_norm,
            "adj_minus_norm": self.adj_minus_norm,
            "partner": self.partner,
            "curvature": self.curvature,
            "voltage": self.voltage,
            "cell_adj": self.cell_adj,
            "cell_adj_norm": self.cell_adj_norm,
            "cell_labels": self.cell_labels,
            "cell_vertex": self.cell_vertex,
            "cell_minority": self.cell_minority,
            "p_parallel": self.p_parallel,
            "p_perp": self.p_perp,
            "wave_coupling": self.wave_coupling,
            "cycle_axes": self.cycle_axes,
            "clock_rope_scale": self.clock_rope_scale,
        }

    def to(self, device):
        for name, tensor in self.items().items():
            setattr(self, name, tensor.to(device))
        return self


class LadderAttentionBias(nn.Module):
    """Founding geometric bias plus optional χ and crossing terms."""

    def __init__(
        self,
        config: DihedralConfig,
        geom: GeometryBuffers,
        ladder: LadderBuffers,
    ) -> None:
        super().__init__()
        self.geom = geom
        self.ladder = ladder
        self.n_heads = config.n_heads
        self.use_chi = config.ladder_enabled("use_chi_bias")
        self.use_crossing = config.ladder_enabled("use_crossing_bias")
        self.q_proj = nn.Linear(config.d_model, 8, bias=False)
        self.k_proj = nn.Linear(config.d_model, 8, bias=False)
        scale = config.geom_bias_scale
        self.gamma_ip = nn.Parameter(torch.full((config.n_heads,), scale))
        self.gamma_shell = nn.Parameter(torch.full((config.n_heads,), 0.5 * scale))
        self.gamma_parity = nn.Parameter(torch.full((config.n_heads,), 0.5 * scale))
        self.gamma_chi = nn.Parameter(torch.full((config.n_heads,), 0.5 * scale))
        self.gamma_cross = nn.Parameter(torch.full((config.n_heads,), 0.5 * scale))
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)

    def _soft_labels(self, z: torch.Tensor):
        dist = pairwise_sq_dists(z, self.geom.roots)
        weights = F.softmax(-dist / 0.25, dim=-1)
        root = weights @ self.geom.roots
        shell = weights @ self.geom.shell.float()
        parity = weights @ self.geom.parity
        chi = weights @ self.ladder.chi
        crossing = weights @ self.ladder.crossing
        return root, shell, parity, chi, crossing

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        q8 = self.q_proj(hidden)
        k8 = self.k_proj(hidden)
        q_root, q_shell, q_parity, q_chi, q_cross = self._soft_labels(q8)
        k_root, k_shell, k_parity, k_chi, k_cross = self._soft_labels(k8)
        ip = torch.matmul(q_root, k_root.transpose(-1, -2)) / 2.0
        shell = 1.0 - (q_shell.unsqueeze(-1) - k_shell.unsqueeze(-2)).abs()
        parity = q_parity.unsqueeze(-1) * k_parity.unsqueeze(-2)
        bias = (
            self.gamma_ip.view(1, -1, 1, 1) * ip.unsqueeze(1)
            + self.gamma_shell.view(1, -1, 1, 1) * shell.unsqueeze(1)
            + self.gamma_parity.view(1, -1, 1, 1) * parity.unsqueeze(1)
        )
        if self.use_chi:
            chi = q_chi.unsqueeze(-1) * k_chi.unsqueeze(-2)
            bias = bias + self.gamma_chi.view(1, -1, 1, 1) * chi.unsqueeze(1)
        if self.use_crossing:
            cross = 1.0 - (q_cross.unsqueeze(-1) - k_cross.unsqueeze(-2)).abs()
            bias = bias + self.gamma_cross.view(1, -1, 1, 1) * cross.unsqueeze(1)
        return bias


class SameSignMessagePassing(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers, ladder: LadderBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.ladder = ladder
        self.scale = config.ladder_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.value = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = hidden.shape
        z = self.down(hidden)
        dist = pairwise_sq_dists(z, self.geom.roots)
        idx = dist.argmin(dim=-1)
        values = self.value(hidden)
        pooled = values.new_zeros(bsz, 240, dim)
        counts = values.new_zeros(bsz, 240, 1)
        ones = values.new_ones(bsz, seq, 1)
        pooled.scatter_add_(1, idx.unsqueeze(-1).expand(-1, -1, dim), values)
        counts.scatter_add_(1, idx.unsqueeze(-1), ones)
        pooled = pooled / counts.clamp_min(1.0)
        mixed_plus = torch.matmul(self.ladder.adj_plus_norm.to(pooled.dtype), pooled)
        mixed_minus = torch.matmul(self.ladder.adj_minus_norm.to(pooled.dtype), pooled)
        signs = self.geom.parity[idx]
        mixed = torch.where(signs.unsqueeze(-1) > 0, mixed_plus.gather(1, idx.unsqueeze(-1).expand(-1, -1, dim)), mixed_minus.gather(1, idx.unsqueeze(-1).expand(-1, -1, dim)))
        return hidden + self.scale * self.out(mixed)


class Cell600MessagePassing(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers, ladder: LadderBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.ladder = ladder
        self.scale = config.ladder_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.value = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = hidden.shape
        z = self.down(hidden)
        dist = pairwise_sq_dists(z, self.geom.roots)
        root_idx = dist.argmin(dim=-1)
        vert = self.ladder.cell_vertex[root_idx]
        values = self.value(hidden)
        pooled = values.new_zeros(bsz, 120, dim)
        counts = values.new_zeros(bsz, 120, 1)
        ones = values.new_ones(bsz, seq, 1)
        pooled.scatter_add_(1, vert.unsqueeze(-1).expand(-1, -1, dim), values)
        counts.scatter_add_(1, vert.unsqueeze(-1), ones)
        pooled = pooled / counts.clamp_min(1.0)
        mixed = torch.matmul(self.ladder.cell_adj_norm.to(pooled.dtype), pooled)
        gathered = torch.gather(mixed, 1, vert.unsqueeze(-1).expand(-1, -1, dim))
        minority = self.ladder.cell_minority[vert].unsqueeze(-1)
        gathered = gathered * (1.0 - 0.25 * minority)
        return hidden + self.scale * self.out(gathered)


class WindowCycle(nn.Module):
    """Cycle the certified e3..e6 window on the 8-D projection."""

    def __init__(self, config: DihedralConfig, ladder: LadderBuffers) -> None:
        super().__init__()
        self.ladder = ladder
        self.scale = config.ladder_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.up = nn.Linear(8, config.d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        z = self.down(hidden)
        cycled = z[..., self.ladder.cycle_axes]
        return hidden + self.scale * self.up(cycled - z)


class HingeGate(nn.Module):
    def __init__(self, config: DihedralConfig, geom: GeometryBuffers, ladder: LadderBuffers) -> None:
        super().__init__()
        self.geom = geom
        self.ladder = ladder
        self.scale = config.ladder_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(5, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        z = self.down(hidden)
        dist = pairwise_sq_dists(z, self.geom.roots)
        idx = dist.argmin(dim=-1)
        feats = torch.stack(
            [
                self.geom.parity[idx],
                self.ladder.chi[idx],
                self.ladder.crossing[idx] * 2.0 - 1.0,
                self.ladder.curvature[idx] * 2.0 - 1.0,
                self.ladder.voltage[idx] * 2.0 - 1.0,
            ],
            dim=-1,
        )
        gate = torch.tanh(self.gate(feats))
        return hidden * (1.0 + self.scale * gate)


class PhononSplit(nn.Module):
    """Split the 8-D residual into Elser–Sloane phonon and phason parts."""

    def __init__(self, config: DihedralConfig, ladder: LadderBuffers) -> None:
        super().__init__()
        self.ladder = ladder
        self.scale = config.ladder_scale
        self.down = nn.Linear(config.d_model, 8, bias=False)
        self.up = nn.Linear(8, config.d_model, bias=False)
        self.mix = nn.Parameter(torch.tensor(0.5))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        z = self.down(hidden)
        phonon = z @ self.ladder.p_parallel.T
        phason = z @ self.ladder.p_perp.T
        mixed = self.mix * phonon + (1.0 - self.mix) * phason
        return hidden + self.scale * self.up(mixed - z)
