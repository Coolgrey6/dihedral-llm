"""Hugging Face config for Dihedral-E8."""

from __future__ import annotations

from typing import Any, Dict, Optional

from transformers import PretrainedConfig


class DihedralConfig(PretrainedConfig):
    model_type = "dihedral_e8"

    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        d_ff: int = 1536,
        max_seq_len: int = 512,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
        tie_embeddings: bool = True,
        rms_eps: float = 1e-6,
        # Master switch. False recovers a matched vanilla decoder.
        use_geometry: bool = True,
        use_soft_quant: bool = True,
        use_geom_attn_bias: bool = True,
        use_clock_gate: bool = True,
        use_parity_gate: bool = True,
        use_graph_mp: bool = False,
        use_fold: bool = True,
        use_quat_nonlinearity: bool = False,
        clock_on_positions: bool = False,
        ste: bool = True,
        quant_temperature: float = 0.35,
        quant_mix: float = 0.15,
        geom_bias_scale: float = 0.08,
        clock_gate_scale: float = 0.12,
        graph_mp_scale: float = 0.05,
        parity_gate_scale: float = 0.05,
        residual_loss_weight: float = 0.0,
        # Model B later-ladder flags. Defaults stay off so Model A is unchanged.
        use_ladder: bool = False,
        use_chi_bias: bool = False,
        use_crossing_bias: bool = False,
        use_same_sign_mp: bool = False,
        use_cell600_mp: bool = False,
        use_window_cycle: bool = False,
        use_hinge_gate: bool = False,
        use_phonon_split: bool = False,
        use_clock_rope: bool = False,
        use_wave_clock: bool = False,
        clock_base: float = 1.618033988749895,
        wave_amplitude: float = 3.0,
        ladder_scale: float = 0.05,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.rope_theta = rope_theta
        self.tie_embeddings = tie_embeddings
        self.rms_eps = rms_eps
        self.use_geometry = use_geometry
        self.use_soft_quant = use_soft_quant
        self.use_geom_attn_bias = use_geom_attn_bias
        self.use_clock_gate = use_clock_gate
        self.use_parity_gate = use_parity_gate
        self.use_graph_mp = use_graph_mp
        self.use_fold = use_fold
        self.use_quat_nonlinearity = use_quat_nonlinearity
        self.clock_on_positions = clock_on_positions
        self.ste = ste
        self.quant_temperature = quant_temperature
        self.quant_mix = quant_mix
        self.geom_bias_scale = geom_bias_scale
        self.clock_gate_scale = clock_gate_scale
        self.graph_mp_scale = graph_mp_scale
        self.parity_gate_scale = parity_gate_scale
        self.residual_loss_weight = residual_loss_weight
        self.use_ladder = use_ladder
        self.use_chi_bias = use_chi_bias
        self.use_crossing_bias = use_crossing_bias
        self.use_same_sign_mp = use_same_sign_mp
        self.use_cell600_mp = use_cell600_mp
        self.use_window_cycle = use_window_cycle
        self.use_hinge_gate = use_hinge_gate
        self.use_phonon_split = use_phonon_split
        self.use_clock_rope = use_clock_rope
        self.use_wave_clock = use_wave_clock
        self.clock_base = clock_base
        self.wave_amplitude = wave_amplitude
        self.ladder_scale = ladder_scale
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        # Aliases expected by Hugging Face generation utilities.
        self.hidden_size = d_model
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_heads
        self.num_key_value_heads = n_heads
        self.max_position_embeddings = max_seq_len

    def geometry_enabled(self, flag: str) -> bool:
        return bool(self.use_geometry and getattr(self, flag))

    def ladder_enabled(self, flag: str) -> bool:
        return bool(self.use_geometry and self.use_ladder and getattr(self, flag))

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        return data


def load_yaml_config(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a mapping")
    return data


def config_from_mapping(data: Dict[str, Any]) -> DihedralConfig:
    model = dict(data.get("model", data))
    known = DihedralConfig().to_dict()
    kwargs = {k: v for k, v in model.items() if k in known or k in DihedralConfig().__dict__}
    # Keep only constructor fields.
    fields = DihedralConfig().__dict__
    ctor = {k: model[k] for k in model if k in fields and not k.startswith("_")}
    return DihedralConfig(**ctor)
