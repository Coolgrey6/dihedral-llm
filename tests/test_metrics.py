from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.eval.metrics import generation_metrics, repetition_rate


def test_repetition_detects_loops():
    looping = "the cat sat the cat sat the cat sat the cat sat".split()
    varied = "lily found a red ball in the garden and smiled".split()
    assert repetition_rate(looping, 3) > repetition_rate(varied, 3)
    metrics = generation_metrics("once upon a time there was a small dog")
    assert metrics["distinct_1"] > 0.5
