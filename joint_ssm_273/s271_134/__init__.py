"""Opt-in 271-134 dynamic receiver graphs with the 102 partner memory."""
from .block import S271134
from .dcca134 import dcca_prior
from .prior import classification_prior

__all__ = ["S271134", "dcca_prior", "classification_prior"]
