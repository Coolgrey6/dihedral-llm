from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.geometry.clock import clock_dimension, clock_scale, fold_weights
from dihedral_llm.geometry.e8 import expected_adjacency_spectrum, expected_gram_spectrum, verify_e8_census
from dihedral_llm.geometry.green import verify_green_selector
from dihedral_llm.geometry.icosians import generate_unit_icosians, verify_shells
from dihedral_llm.geometry.residuals import pair_residual, random_matching_mean_residual


def _norm(spec):
    return {(0.0 if float(k) == 0 else float(k)): int(v) for k, v in spec.items()}


def test_e8_census():
    census = verify_e8_census()
    assert census["n_roots"] == 240
    assert census["n_edges"] == 6720
    assert census["degree_min"] == 56
    assert _norm(census["gram_spectrum"]) == expected_gram_spectrum()
    assert _norm(census["adjacency_spectrum"]) == expected_adjacency_spectrum()


def test_icosians_and_shells():
    assert generate_unit_icosians().shape == (120, 4)
    shells = verify_shells()
    assert shells["inner_count"] == 120
    assert shells["outer_count"] == 120
    assert abs(shells["outer_radius_mean"] - shells["phi"]) < 1e-9


def test_green_selector():
    green = verify_green_selector()
    assert green["shell_agreement"] == 224
    assert abs(green["edge_correlation"] - 3 / 28) < 1e-12
    assert green["same_sign_edges"] == 3720
    assert green["label_sum"] == 0
    assert green["orbits_passing_phi"] == 240


def test_clock_and_fold():
    seq = [clock_dimension(n) for n in range(14)]
    assert seq == [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2]
    assert abs(clock_scale(7) - ((1 + 5 ** 0.5) / 2) ** (-8)) < 1e-12
    weights = fold_weights(3)
    assert list(weights[2:6]) == [1.0, 1.0, 1.0, 1.0]
    assert weights[0] < 1.0


def test_residuals():
    assert pair_residual(1, -1) == 0.0
    assert pair_residual(1, 1) > 0.0
    assert random_matching_mean_residual() > 0.0
