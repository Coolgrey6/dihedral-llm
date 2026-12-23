#!/usr/bin/env python3
"""Recompute the Dihedral Core census used as model buffers."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.geometry.clock import clock_period_table
from dihedral_llm.geometry.e8 import expected_adjacency_spectrum, expected_gram_spectrum, verify_e8_census
from dihedral_llm.geometry.green import verify_green_selector
from dihedral_llm.geometry.icosians import verify_shells
from dihedral_llm.geometry.ladder import verify_ladder
from dihedral_llm.geometry.residuals import residual_report


def _norm_spec(spec):
    return {float(k) if float(k) != 0 else 0.0: int(v) for k, v in spec.items()}


def main() -> int:
    census = verify_e8_census()
    shells = verify_shells()
    green = verify_green_selector()
    ladder = verify_ladder()
    report = {
        "e8": census,
        "shells": shells,
        "green": green,
        "ladder": ladder,
        "clock": clock_period_table(),
        "residuals": residual_report(),
    }
    ok = True
    checks = []

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        checks.append({"name": name, "pass": bool(cond), "detail": detail})
        print(("PASS" if cond else "FAIL"), name, detail)

    check("240 roots", census["n_roots"] == 240)
    check("length sqrt(2)", abs(census["length_min"] - 2 ** 0.5) < 1e-12)
    check("degree 56", census["degree_min"] == 56 and census["degree_max"] == 56)
    check("6720 edges", census["n_edges"] == 6720)
    check("gram spectrum", _norm_spec(census["gram_spectrum"]) == expected_gram_spectrum(), str(census["gram_spectrum"]))
    check("adjacency spectrum", _norm_spec(census["adjacency_spectrum"]) == expected_adjacency_spectrum())
    check("two shells of 120", shells["inner_count"] == 120 and shells["outer_count"] == 120)
    check("outer/inner = phi", abs(shells["outer_radius_mean"] / shells["inner_radius_mean"] - shells["phi"]) < 1e-9)
    check("green agrees on 224", green["shell_agreement"] == 224)
    check("green edge correlation +3/28", abs(green["edge_correlation"] - 3 / 28) < 1e-12)
    check("green same-sign edges 3720", green["same_sign_edges"] == 3720)
    check("all orbits pass phi", green["orbits_passing_phi"] == 240)
    check("clock apex D=8", clock_period_table()[7]["D"] == 8)
    check("chi disagrees with Green on 120", ladder["chi_disagree_green"] == 120)
    check("16 crossings", ladder["crossings"] == 16)
    check("matching 64/56", ladder["curvature_hinges"] == 64 and ladder["voltage_hinges"] == 56)
    check("cycle flips 64 Green labels", ladder["cycle_flips"] == 64)
    check("600-cell 644/76", ladder["cell600_same"] == 644 and ladder["cell600_opposite"] == 76)
    check("112/8 metric frame", ladder["majority_frame_rank"] == 10 and ladder["minority_frame_rank"] == 4)
    check("phonon fraction 0.388197", abs(ladder["phonon_fraction"] - 0.3881966011250105) < 1e-9)

    out = os.path.join(ROOT, "runs", "geometry_verify.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"ok": ok, "checks": checks, "report": report}, handle, indent=2)
    print("wrote", out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
