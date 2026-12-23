"""Backward-compatible facade over :mod:`operators`.

The Bellman operators were split into ``operators/`` so that the pure math
(expectations, Q-values, backups) lives apart from orchestration. This module
re-exports the previous public names so existing imports keep working.
"""

from .operators import (
    action_value,
    action_values,
    greedy_policy_from_values,
    optimality_backup,
    optimality_residual,
    policy_backup,
)

__all__ = [
    "action_value",
    "action_values",
    "greedy_policy_from_values",
    "optimality_backup",
    "optimality_residual",
    "policy_backup",
]
