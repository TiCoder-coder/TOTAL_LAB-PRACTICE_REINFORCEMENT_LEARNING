"""Backward-compatible facade over :mod:`empirical`.

The empirical model code was split into ``empirical/`` so estimation,
validation and prediction can be read independently. This module re-exports
the previous public names so existing imports keep working.
"""

from .empirical import (
    assess_model_predictions,
    estimate_empirical_mdp,
    validate_empirical_mdp,
)

__all__ = [
    "assess_model_predictions",
    "estimate_empirical_mdp",
    "validate_empirical_mdp",
]
