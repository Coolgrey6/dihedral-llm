"""Shared numeric constants from the Dihedral Core notes."""

from __future__ import annotations

import math

PHI = (1.0 + math.sqrt(5.0)) / 2.0
PHI_INV = PHI - 1.0  # φ⁻¹ = φ - 1
SIGMA = (1.0 - math.sqrt(5.0)) / 2.0  # Galois conjugate of φ
TAU = PHI

# C(φ) = ½(φ + i + φ⁻¹ j)
C_PHI = (0.5 * PHI, 0.5, 0.5 * PHI_INV, 0.0)

ROOT_LENGTH = math.sqrt(2.0)
N_ROOTS = 240
ROOT_DIM = 8

# Tetrahedral deficit and one-fifth twist
TETRA_DIHEDRAL = math.acos(1.0 / 3.0)
DEFICIT = 2.0 * math.pi - 5.0 * TETRA_DIHEDRAL
TWIST = DEFICIT / 5.0

# Clock
CLOCK_PERIOD = 14
CLOCK_PEAK = 8
