"""Weighted random sampling (alias method and reservoir sampling), built from scratch."""

from .sampler import AliasMethod, reservoir_sample

__version__ = "0.1.0"

__all__ = ["AliasMethod", "reservoir_sample"]
