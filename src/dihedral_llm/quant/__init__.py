"""Fast O(8) E8 lattice quantization for LLM KV-caches, weights, and adapters."""

from .e8_quant import (
    E8_OPT_SCALE,
    SCALAR_OPT_STEP,
    QuantizedKVCache,
    e8_ball_count,
    e8_ball_kmax,
    fwht,
    nearest_d8,
    nearest_e8,
    nearest_e8_ball,
    quantize_e8_ball,
    quantize_linear_weights,
    quantize_scalar_rtn,
    quantize_tensor,
    rht_forward,
    rht_inverse,
    sigma3,
)

__all__ = [
    "E8_OPT_SCALE",
    "SCALAR_OPT_STEP",
    "QuantizedKVCache",
    "e8_ball_count",
    "e8_ball_kmax",
    "fwht",
    "nearest_d8",
    "nearest_e8",
    "nearest_e8_ball",
    "quantize_e8_ball",
    "quantize_linear_weights",
    "quantize_scalar_rtn",
    "quantize_tensor",
    "rht_forward",
    "rht_inverse",
    "sigma3",
]
