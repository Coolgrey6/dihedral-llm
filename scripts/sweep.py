#!/usr/bin/env python3
"""Short hyperparameter sweep for learning rate, bias strength, and temperature."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.models.config import load_yaml_config
from dihedral_llm.train.trainer import train_from_config


def deep_update(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_update(dst[key], value)
        else:
            dst[key] = value
    return dst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default="configs/sweep.yaml")
    args = parser.parse_args()
    spec = load_yaml_config(args.sweep)
    base = load_yaml_config(spec["base_config"])
    max_steps = int(spec.get("sweep", {}).get("max_steps", 400))
    results = []
    for trial in spec["sweep"]["trials"]:
        cfg = copy.deepcopy(base)
        deep_update(cfg, {k: v for k, v in trial.items() if k != "name"})
        cfg.setdefault("train", {})["max_steps"] = max_steps
        cfg["train"]["eval_every"] = int(spec["sweep"].get("eval_every", 100))
        cfg["train"]["save_every"] = max_steps
        print("=== trial", trial["name"], "===")
        out = train_from_config(cfg, resume=False)
        val = None
        for row in reversed(out["history"]):
            if "val_loss" in row:
                val = row["val_loss"]
                break
        results.append({"name": trial["name"], "val_loss": val, "output_dir": out["output_dir"]})
    path = os.path.join("runs", "sweep_results.json")
    os.makedirs("runs", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print("wrote", path)
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
