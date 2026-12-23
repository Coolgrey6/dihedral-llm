#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dihedral_llm.models.config import config_from_mapping, load_yaml_config
from dihedral_llm.models.modeling import DihedralForCausalLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = config_from_mapping(load_yaml_config(args.config))
    model = DihedralForCausalLM(cfg)
    n = model.count_parameters()
    print(
        f"{args.config}: {n:,} trainable parameters  "
        f"geometry={cfg.use_geometry}  ladder={getattr(cfg, 'use_ladder', False)}"
    )


if __name__ == "__main__":
    main()
