"""Policy improvement helpers used by policy iteration."""

from __future__ import annotations

import numpy as np

from ..contracts import EmpiricalMDP
from .operators import action_values


def initial_policy(model: EmpiricalMDP) -> np.ndarray:
    """Pick the first known action per state, ``-1`` when nothing is known."""
    policy = np.full(model.num_states + 1, -1, dtype=np.int64)
    for state in range(model.num_states):
        supported = np.flatnonzero(model.known_action_mask[state])
        if supported.size:
            policy[state] = int(supported[0])
    return policy


def preserve_tied_actions(
    model: EmpiricalMDP,
    values: np.ndarray,
    current_policy: np.ndarray,
    greedy_policy: np.ndarray,
    gamma: float,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Keep the current action when it is tied with the best Q-value.

    This avoids oscillating between equally good actions, which would make
    policy iteration report spurious changes.
    """
    q_values = action_values(model, values, gamma)
    stabilized = greedy_policy.copy()
    for state in range(model.num_states):
        action = int(current_policy[state])
        if action < 0 or not model.known_action_mask[state, action]:
            continue
        best = float(np.max(q_values[state]))
        if float(q_values[state, action]) >= best - tolerance:
            stabilized[state] = action
    return stabilized


def policy_edge_count(model: EmpiricalMDP, policy: np.ndarray) -> int:
    """Count the stored successor edges reachable through ``policy``."""
    valid_states = np.flatnonzero(policy[: model.num_states] >= 0)
    if valid_states.size == 0:
        return 0
    row_indices = valid_states * model.num_actions + policy[valid_states]
    return int(np.sum(model.row_offsets[row_indices + 1] - model.row_offsets[row_indices]))
