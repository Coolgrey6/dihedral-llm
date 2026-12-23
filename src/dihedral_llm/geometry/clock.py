"""14-step dimensional clock, golden scale, and Theory III folding weights."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .constants import CLOCK_PEAK, CLOCK_PERIOD, PHI, ROOT_DIM


def clock_dimension(n: int) -> int:
    """D(n) = 8 − |(n mod 14) − 7|."""
    t = n % CLOCK_PERIOD
    return CLOCK_PEAK - abs(t - 7)


def clock_phase(n: int) -> str:
    t = n % CLOCK_PERIOD
    if t == 7:
        return "apex"
    if t < 7:
        return "ascent"
    return "descent"


def clock_scale(n: int, base: float = PHI) -> float:
    """λ(n) = base ** ((−1)^n · D(n))."""
    return float(base ** (((-1) ** n) * clock_dimension(n)))


def clock_coupling(n: int, base: float = PHI) -> float:
    """κ(n) = base ** (−|D(n) − 4|). Peaks at the 4-dimensional steps."""
    return float(base ** (-abs(clock_dimension(n) - 4)))


def clock_period_table() -> List[Dict[str, float]]:
    rows = []
    for n in range(CLOCK_PERIOD):
        rows.append(
            {
                "n": n,
                "D": clock_dimension(n),
                "phase": clock_phase(n),
                "lambda": clock_scale(n),
                "coupling": clock_coupling(n),
            }
        )
    return rows


def active_window(n: int, certified_peak_window: bool = True) -> np.ndarray:
    """Boolean mask of length 8 for coordinates that keep weight 1.

    Default certified rule: when D(n) = 4, open coordinates 3,4,5,6 (1-based),
    matching Theory XIII. Otherwise open the first D(n) coordinates.
    """
    d = clock_dimension(n)
    mask = np.zeros(ROOT_DIM, dtype=np.float64)
    if certified_peak_window and d == 4:
        mask[2:6] = 1.0
    else:
        mask[:d] = 1.0
    return mask


def fold_weights(n: int, base: float = PHI, certified_peak_window: bool = True) -> np.ndarray:
    """Coordinate weights: 1 on the active window, base^{−(8−D)} elsewhere."""
    d = clock_dimension(n)
    inactive = base ** (-(ROOT_DIM - d))
    mask = active_window(n, certified_peak_window=certified_peak_window)
    return np.where(mask > 0.5, 1.0, inactive).astype(np.float64)


def mean_coupling() -> float:
    return float(np.mean([clock_coupling(n) for n in range(CLOCK_PERIOD)]))
