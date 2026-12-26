# Licensing

This repository is dual-licensed under **AGPL-3.0-or-later** for open-source use and a **commercial non-AGPL license** for proprietary deployments.

## Open-Source License (`AGPL-3.0-or-later`)

The codebase is licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`), matching `pyproject.toml` and the full license text in [`../LICENSE`](../LICENSE).

- Permits research, evaluation, modification, and redistribution under AGPLv3 terms.
- Requires source disclosure when modified versions are offered as a network service (fitting public demos such as Hugging Face Spaces).
- Aligns with prior public E₈ transformer work (`Sovereign-Lila-E8`, AGPLv3) in the same copyleft family.

## Commercial Non-AGPL License

Organizations deploying the `E8P` Triton CUDA kernels (`src/dihedral_llm/quant/e8p_codec.py`, `src/dihedral_llm/quant/e8p_triton.py`), `PackedE8Linear`, Block-8 `GPTQ + E8P` calibration (`src/dihedral_llm/quant/e8p_gptq.py`), or other repository modules inside proprietary products, closed-source appliances, or hosted commercial services without AGPL source-disclosure obligations may obtain a commercial non-AGPL license directly from the copyright holder (Donald Bugden / DihedralCore).

Commercial licensing and custom kernel integration inquiries: **`donniebugden75@gmail.com`**

## Scope & Third-Party Assets

- The Dihedral Core notes, essays, and website remain under their own terms. This repository implements public mathematical formulas as code; it does not relicense the source essays.
- Third-party pretrained model weights and datasets (`meta-llama/Llama-3.1-8B-Instruct` under the Llama 3.1 Community License, `Qwen2.5`, `TinyStories`, `FineWeb-Edu`, `OpenHermes`, `WikiText-2`, `GSM8K`) retain their own licenses. Follow those licenses when redistributing weights, outputs, or processed data.
- Do not commit private dataset dumps or Hugging Face Hub tokens.
