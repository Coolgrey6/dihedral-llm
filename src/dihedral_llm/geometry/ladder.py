"""Later-ladder discrete objects used as Model B inductive biases.

These buffers recover published Dihedral Core counts. They are combinatorial
labels and graphs, not physical charges or a Regge action.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from .constants import PHI, ROOT_DIM
from .e8 import cached_adjacency, cached_roots
from .green import cached_green_labels
from .icosians import cached_projection, elser_sloane_matrix, generate_unit_icosians

# Certificate matching M_120 in the site's 8-D root order.
SITE_MATCHING_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 4), (1, 5), (2, 6), (3, 7), (8, 12), (9, 13), (10, 14), (11, 15),
    (16, 20), (17, 21), (18, 22), (19, 23), (24, 48), (25, 49), (26, 50), (27, 51),
    (28, 32), (29, 33), (30, 34), (31, 35), (36, 40), (37, 41), (38, 42), (39, 43),
    (44, 64), (45, 65), (46, 66), (47, 67), (52, 56), (53, 57), (54, 58), (55, 59),
    (60, 68), (61, 69), (62, 70), (63, 71), (72, 76), (73, 77), (74, 78), (75, 79),
    (80, 84), (81, 85), (82, 86), (83, 87), (88, 92), (89, 93), (90, 94), (91, 95),
    (96, 104), (97, 105), (98, 106), (99, 107), (100, 108), (101, 110), (102, 109),
    (103, 111), (112, 113), (114, 115), (116, 117), (118, 119), (120, 121),
    (122, 123), (124, 125), (126, 127), (128, 129), (130, 131), (132, 133),
    (134, 135), (136, 137), (138, 139), (140, 141), (142, 143), (144, 145),
    (146, 147), (148, 149), (150, 151), (152, 153), (154, 155), (156, 157),
    (158, 159), (160, 161), (162, 163), (164, 165), (166, 167), (168, 169),
    (170, 171), (172, 173), (174, 175), (176, 177), (178, 179), (180, 181),
    (182, 183), (184, 185), (186, 187), (188, 189), (190, 191), (192, 193),
    (194, 195), (196, 197), (198, 199), (200, 201), (202, 203), (204, 205),
    (206, 207), (208, 209), (210, 211), (212, 213), (214, 215), (216, 217),
    (218, 219), (220, 221), (222, 223), (224, 225), (226, 227), (228, 229),
    (230, 231), (232, 233), (234, 235), (236, 237), (238, 239),
)

# Certified clock window on the site: 0-based axes e3..e6.
WINDOW_AXES = (3, 4, 5, 6)


def generate_site_order_roots() -> np.ndarray:
    """E₈ roots in the public Dihedral Core order used by Series S."""
    roots = []
    for i in range(ROOT_DIM):
        for j in range(i + 1, ROOT_DIM):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    vec = np.zeros(ROOT_DIM, dtype=np.float64)
                    vec[i] = si
                    vec[j] = sj
                    roots.append(vec)
    half = []

    def rec(pos: int, cur: list, minus_count: int) -> None:
        if pos == ROOT_DIM:
            if minus_count % 2 == 0:
                half.append(cur[:])
            return
        cur[pos] = 1.0
        rec(pos + 1, cur, minus_count)
        cur[pos] = -1.0
        rec(pos + 1, cur, minus_count + 1)

    rec(0, [1.0] * ROOT_DIM, 0)
    for vec in half:
        roots.append([0.5 * x for x in vec])
    arr = np.asarray(roots, dtype=np.float64)
    if arr.shape != (240, 8):
        raise RuntimeError(f"site-order roots have shape {arr.shape}")
    return arr


@lru_cache(maxsize=1)
def site_to_lex_index() -> np.ndarray:
    """Map site-order root indices onto this repo's lexicographic order."""
    site = generate_site_order_roots()
    lex = cached_roots()
    mapping = np.empty(240, dtype=np.int64)
    for i, vec in enumerate(site):
        dist = np.linalg.norm(lex - vec, axis=1)
        j = int(dist.argmin())
        if dist[j] > 1e-8:
            raise RuntimeError("site-order root missing from lexicographic census")
        mapping[i] = j
    if len(set(mapping.tolist())) != 240:
        raise RuntimeError("site-to-lex map is not bijective")
    mapping.setflags(write=False)
    return mapping


def coordinate_charge(roots: np.ndarray | None = None) -> np.ndarray:
    """Theory XVI χ: sign of the coordinate sum; first nonzero coord breaks ties."""
    if roots is None:
        roots = cached_roots()
    chi = np.zeros(roots.shape[0], dtype=np.int64)
    for i, vec in enumerate(roots):
        total = float(vec.sum())
        if abs(total) > 1e-12:
            chi[i] = 1 if total > 0.0 else -1
            continue
        for value in vec:
            if abs(value) > 1e-12:
                chi[i] = 1 if value > 0.0 else -1
                break
        if chi[i] == 0:
            raise RuntimeError("zero root has no coordinate charge")
    return chi


def crossing_mask() -> np.ndarray:
    """True on the 16 roots where Green parity disagrees with the icosian shell."""
    _, shell, _ = cached_projection()
    _, labels = cached_green_labels()
    shell_labels = np.where(shell == 0, -1, 1)
    return labels != shell_labels


def same_sign_adjacencies(labels: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (A_same, A_plus, A_minus) for the Green labeling."""
    if labels is None:
        _, labels = cached_green_labels()
    adj = cached_adjacency()
    same = adj * (labels[:, None] == labels[None, :]).astype(np.float64)
    plus = same * ((labels[:, None] > 0) & (labels[None, :] > 0)).astype(np.float64)
    minus = same * ((labels[:, None] < 0) & (labels[None, :] < 0)).astype(np.float64)
    np.fill_diagonal(same, 0.0)
    np.fill_diagonal(plus, 0.0)
    np.fill_diagonal(minus, 0.0)
    return same, plus, minus


def certificate_matching() -> np.ndarray:
    """M_120 in lexicographic root order, shape (120, 2)."""
    mapping = site_to_lex_index()
    pairs = np.array([(mapping[i], mapping[j]) for i, j in SITE_MATCHING_PAIRS], dtype=np.int64)
    return pairs


def matching_partner() -> np.ndarray:
    partner = np.full(240, -1, dtype=np.int64)
    for i, j in certificate_matching():
        partner[i] = j
        partner[j] = i
    if np.any(partner < 0):
        raise RuntimeError("certificate matching is not perfect")
    return partner


def hinge_features() -> Dict[str, np.ndarray]:
    """Per-root curvature/voltage marks from the certificate matching."""
    _, labels = cached_green_labels()
    partner = matching_partner()
    same = (labels == labels[partner]).astype(np.int64)
    voltage = 1 - same
    return {
        "partner": partner,
        "curvature": same,  # 1 on same-sign hinges
        "voltage": voltage,  # Q_e = 1 on opposite-sign hinges
    }


def cycle_window(roots: np.ndarray | None = None) -> np.ndarray:
    """Apply the certified cycle e3 → e4 → e5 → e6 → e3."""
    if roots is None:
        roots = cached_roots()
    out = np.array(roots, copy=True)
    a, b, c, d = WINDOW_AXES
    out[:, b] = roots[:, a]
    out[:, c] = roots[:, b]
    out[:, d] = roots[:, c]
    out[:, a] = roots[:, d]
    return out


def cycle_index_map() -> np.ndarray:
    """Image index of each root under the window cycle."""
    roots = cached_roots()
    cycled = cycle_window(roots)
    mapping = np.empty(240, dtype=np.int64)
    for i, vec in enumerate(cycled):
        dist = np.linalg.norm(roots - vec, axis=1)
        j = int(dist.argmin())
        if dist[j] > 1e-8:
            raise RuntimeError("window cycle left the root system")
        mapping[i] = j
    return mapping


def cell600_graph() -> Dict[str, np.ndarray]:
    """Unit 600-cell graph and Green labels inherited from the outer shell."""
    icos = generate_unit_icosians()
    dots = icos @ icos.T
    adj = (np.abs(dots - 0.5 * PHI) < 1e-8).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    coords, shell, _ = cached_projection()
    _, labels = cached_green_labels()
    outer = np.where(shell == 1)[0]
    vertex_of_root = np.full(240, -1, dtype=np.int64)
    labels_600 = np.zeros(120, dtype=np.int64)
    for root_idx in range(240):
        point = coords[root_idx] if shell[root_idx] == 0 else coords[root_idx] / PHI
        vid = int(np.linalg.norm(icos - point, axis=1).argmin())
        vertex_of_root[root_idx] = vid
    for root_idx in outer:
        labels_600[vertex_of_root[root_idx]] = labels[root_idx]
    minority = labels_600 < 0
    return {
        "vertices": icos,
        "adjacency": adj,
        "labels": labels_600,
        "vertex_of_root": vertex_of_root,
        "minority": minority.astype(np.int64),
    }


def phonon_projectors() -> Dict[str, np.ndarray]:
    """Projectors for E∥, E⊥, and the clock window W = span(e3..e6)."""
    frame = elser_sloane_matrix()
    e_par = frame[:, :4]
    e_perp = frame[:, 4:]
    window = np.zeros((ROOT_DIM, 4), dtype=np.float64)
    for col, axis in enumerate(WINDOW_AXES):
        window[axis, col] = 1.0
    p_par = e_par @ e_par.T
    p_perp = e_perp @ e_perp.T
    p_win = window @ window.T
    phonon = 0.25 * float(np.trace(p_par @ p_win))
    gram = e_par.T @ window
    svals = np.linalg.svd(gram, compute_uv=False)
    angles = np.degrees(np.arccos(np.clip(svals, 0.0, 1.0)))
    return {
        "p_parallel": p_par,
        "p_perp": p_perp,
        "p_window": p_win,
        "phonon_fraction": np.array(phonon),
        "principal_angles_deg": angles,
    }


def _metric_frame_rank(points: np.ndarray) -> int:
    """Rank of the 10×10 directional Gram operator on unit 4-vectors."""
    mats = []
    for vec in points:
        outer = np.outer(vec, vec)
        packed = [outer[i, i] for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                packed.append(np.sqrt(2.0) * outer[i, j])
        v = np.asarray(packed, dtype=np.float64)
        mats.append(np.outer(v, v))
    gram = np.mean(mats, axis=0)
    evals = np.linalg.eigvalsh(gram)
    return int((evals > 1e-8).sum())


def verify_ladder() -> Dict[str, object]:
    """Recompute the later-ladder counts used by Model B."""
    roots = cached_roots()
    _, labels = cached_green_labels()
    _, shell, _ = cached_projection()
    chi = coordinate_charge(roots)
    shell_labels = np.where(shell == 0, -1, 1)
    crossings = crossing_mask()
    same, plus, minus = same_sign_adjacencies(labels)
    pairs = certificate_matching()
    adj = cached_adjacency()
    hinge_same = int((labels[pairs[:, 0]] == labels[pairs[:, 1]]).sum())
    adjacent = int(sum(adj[i, j] > 0 for i, j in pairs))
    cycle_map = cycle_index_map()
    cycle_flips = int((labels[cycle_map] != labels).sum())
    cell = cell600_graph()
    cii, cjj = np.where(np.triu(cell["adjacency"], 1) > 0)
    cell_same = int((cell["labels"][cii] == cell["labels"][cjj]).sum())
    cell_opp = int((cell["labels"][cii] != cell["labels"][cjj]).sum())
    proj = phonon_projectors()
    majority = cell["vertices"][cell["minority"] == 0]
    minority = cell["vertices"][cell["minority"] == 1]
    window_mass = float((roots[:, list(WINDOW_AXES)] ** 2).sum())
    return {
        "chi_plus": int((chi > 0).sum()),
        "chi_disagree_green": int((chi != labels).sum()),
        "chi_disagree_shell": int((chi != shell_labels).sum()),
        "chi_disagree_product": int((chi != labels * shell_labels).sum()),
        "crossings": int(crossings.sum()),
        "crossings_inner": int((crossings & (shell == 0)).sum()),
        "crossings_outer": int((crossings & (shell == 1)).sum()),
        "same_sign_edges": int(same.sum() / 2),
        "plus_edges": int(plus.sum() / 2),
        "minus_edges": int(minus.sum() / 2),
        "matching_hinges": int(pairs.shape[0]),
        "matching_adjacent": adjacent,
        "curvature_hinges": hinge_same,
        "voltage_hinges": int(pairs.shape[0] - hinge_same),
        "cycle_flips": cycle_flips,
        "cycle_kept": 240 - cycle_flips,
        "window_mass": window_mass,
        "cell600_edges": int(cell["adjacency"].sum() / 2),
        "cell600_same": cell_same,
        "cell600_opposite": cell_opp,
        "minority_count": int(cell["minority"].sum()),
        "majority_frame_rank": _metric_frame_rank(majority),
        "minority_frame_rank": _metric_frame_rank(minority),
        "phonon_fraction": float(proj["phonon_fraction"]),
        "principal_angles_deg": [float(x) for x in proj["principal_angles_deg"]],
    }
