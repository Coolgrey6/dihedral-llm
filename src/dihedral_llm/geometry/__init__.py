"""Frozen Dihedral Core geometry used as transformer inductive bias."""

from .clock import (
    clock_coupling,
    clock_dimension,
    clock_period_table,
    clock_phase,
    clock_scale,
    fold_weights,
    mean_coupling,
)
from .constants import C_PHI, DEFICIT, N_ROOTS, PHI, ROOT_DIM, TWIST
from .e8 import (
    adjacency_matrix,
    cached_adjacency,
    cached_gram,
    cached_roots,
    generate_e8_roots,
    gram_matrix,
    verify_e8_census,
)
from .green import cached_green_labels, green_potential, median_parity, verify_green_selector
from .icosians import cached_projection, generate_unit_icosians, verify_shells
from .ladder import (
    WINDOW_AXES,
    cell600_graph,
    certificate_matching,
    coordinate_charge,
    crossing_mask,
    verify_ladder,
)
from .residuals import residual_report

__all__ = [
    "C_PHI",
    "DEFICIT",
    "N_ROOTS",
    "PHI",
    "ROOT_DIM",
    "TWIST",
    "adjacency_matrix",
    "cached_adjacency",
    "cached_gram",
    "cached_green_labels",
    "cached_projection",
    "cached_roots",
    "clock_coupling",
    "clock_dimension",
    "clock_period_table",
    "clock_phase",
    "clock_scale",
    "fold_weights",
    "generate_e8_roots",
    "generate_unit_icosians",
    "gram_matrix",
    "green_potential",
    "mean_coupling",
    "median_parity",
    "residual_report",
    "WINDOW_AXES",
    "cell600_graph",
    "certificate_matching",
    "coordinate_charge",
    "crossing_mask",
    "verify_e8_census",
    "verify_green_selector",
    "verify_ladder",
    "verify_shells",
]
