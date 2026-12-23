#!/usr/bin/env python3
"""Compare baseline, Model A, and Model B history.json files."""

from __future__ import annotations

import argparse
import json


def last_val(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        history = json.load(handle)
    val = None
    train = None
    for row in history:
        if "val_loss" in row:
            val = row["val_loss"]
        if "train_loss" in row:
            train = row["train_loss"]
    return train, val


def _print_run(name: str, path: str):
    train, val = last_val(path)
    print(f"{name:10s} train={train}  val={val}")
    return val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, help="path to baseline history.json")
    parser.add_argument("--geometry", default=None, help="path to Model A / geometry history.json")
    parser.add_argument("--model-a", dest="model_a", default=None, help="alias for --geometry")
    parser.add_argument("--model-b", dest="model_b", default=None, help="path to Model B history.json")
    args = parser.parse_args()

    model_a = args.model_a or args.geometry
    if model_a is None and args.model_b is None:
        raise SystemExit("provide --geometry / --model-a and/or --model-b")

    b_val = _print_run("baseline", args.baseline)
    a_val = _print_run("model_a", model_a) if model_a else None
    m_val = _print_run("model_b", args.model_b) if args.model_b else None

    if b_val is not None and a_val is not None:
        print(f"val delta (baseline - model_a) = {b_val - a_val:+.4f}")
    if b_val is not None and m_val is not None:
        print(f"val delta (baseline - model_b) = {b_val - m_val:+.4f}")
    if a_val is not None and m_val is not None:
        print(f"val delta (model_a - model_b) = {a_val - m_val:+.4f}")
        print("positive delta means the second named run ended with lower validation loss")


if __name__ == "__main__":
    main()
