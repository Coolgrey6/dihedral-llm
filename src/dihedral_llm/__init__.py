"""Dihedral-E8: a geometrically biased small language model."""

from .models.config import DihedralConfig
from .models.modeling import DihedralForCausalLM

__version__ = "0.1.0"
__all__ = ["DihedralConfig", "DihedralForCausalLM", "__version__"]
