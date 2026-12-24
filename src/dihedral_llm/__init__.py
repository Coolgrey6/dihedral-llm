"""Dihedral-E8: a geometrically biased small language model."""

__version__ = "0.1.0"
__all__ = ["DihedralConfig", "DihedralForCausalLM", "__version__"]


def __getattr__(name: str):
    if name == "DihedralConfig":
        from .models.config import DihedralConfig
        return DihedralConfig
    if name == "DihedralForCausalLM":
        from .models.modeling import DihedralForCausalLM
        return DihedralForCausalLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
