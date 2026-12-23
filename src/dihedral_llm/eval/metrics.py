"""Simple coherence and repetition metrics for generated text."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence


def distinct_n(tokens: Sequence[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def repetition_rate(tokens: Sequence[str], n: int = 3) -> float:
    """Fraction of n-grams that are repeats of an earlier n-gram."""
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / max(len(grams), 1)


def loop_score(tokens: Sequence[str], window: int = 16) -> float:
    """1 if a window of tokens reappears later as an exact copy, else a soft rate."""
    if len(tokens) < 2 * window:
        return 0.0
    hits = 0
    total = 0
    seen = {}
    for i in range(len(tokens) - window + 1):
        key = tuple(tokens[i : i + window])
        total += 1
        if key in seen and i - seen[key] >= window:
            hits += 1
        seen.setdefault(key, i)
    return hits / max(total, 1)


def generation_metrics(text: str) -> Dict[str, float]:
    tokens = text.split()
    return {
        "n_tokens": float(len(tokens)),
        "distinct_1": distinct_n(tokens, 1),
        "distinct_2": distinct_n(tokens, 2),
        "distinct_3": distinct_n(tokens, 3),
        "repeat_3": repetition_rate(tokens, 3),
        "loop_16": loop_score(tokens, 16),
        "mean_word_len": (sum(len(t) for t in tokens) / max(len(tokens), 1)),
    }


def mean_metrics(rows: Iterable[Dict[str, float]]) -> Dict[str, float]:
    rows = list(rows)
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}
