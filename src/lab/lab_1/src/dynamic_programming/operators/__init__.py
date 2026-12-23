"""Pure Bellman operators for the empirical MDP.

This package contains the mathematical core of planning: expectation over
successor states, action values, and the Bellman backups. Everything here is
side-effect free and operates only on arrays from :class:`EmpiricalMDP`.
"""

from .backups import (
    greedy_policy_from_values,
    optimality_backup,
    optimality_residual,
    policy_backup,
)
from .expectations import edge_rows, successor_expectations
from .q_values import action_value, action_values

__all__ = [
    "action_value",
    "action_values",
    "edge_rows",
    "greedy_policy_from_values",
    "optimality_backup",
    "optimality_residual",
    "policy_backup",
    "successor_expectations",
]
