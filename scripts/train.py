#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.models.config import load_yaml_config
from dihedral_llm.train.trainer import train_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dihedral-E8 or a matched baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    if args.max_steps is not None:
        cfg.setdefault("train", {})["max_steps"] = args.max_steps
    if args.output_dir:
        cfg.setdefault("train", {})["output_dir"] = args.output_dir
    train_from_config(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
