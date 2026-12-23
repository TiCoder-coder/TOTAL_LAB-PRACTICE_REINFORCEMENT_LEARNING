"""Bellman backup operators and greedy policy extraction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ...contracts import EmpiricalMDP
from .expectations import edge_rows, successor_expectations
from .q_values import action_values


def optimality_backup(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
    """Apply the Bellman optimality operator ``T V = max_a Q(s, a)``.

    The returned array has ``num_states + 1`` entries; unsupported states and
    the terminal entry stay at ``0``.
    """
    q_values = action_values(model, values, gamma)
    supported = np.any(model.known_action_mask, axis=1)
    backup = np.zeros(model.num_states + 1, dtype=np.float64)
    backup[: model.num_states][supported] = q_values[supported].max(axis=1)
    return backup


def policy_backup(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    policy: NDArray[np.int64],
    gamma: float,
) -> NDArray[np.float64]:
    """Apply the policy evaluation operator ``T_pi V = Q(s, pi(s))``."""
    expectations = successor_expectations(model, values, edge_rows(model))
    backup = np.zeros(model.num_states + 1, dtype=np.float64)
    ordinary_policy = policy[: model.num_states]
    supported = ordinary_policy >= 0
    states = np.flatnonzero(supported)
    actions = ordinary_policy[supported]
    backup[states] = model.expected_rewards[states, actions] + gamma * expectations[states, actions]
    return backup


def greedy_policy_from_values(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.int64]:
    """Return ``argmax_a Q(s, a)`` per state, ``-1`` where no action is known."""
    q_values = action_values(model, values, gamma)
    policy = np.full(model.num_states + 1, -1, dtype=np.int64)
    supported = np.any(np.isfinite(q_values), axis=1)
    policy[: model.num_states][supported] = np.argmax(q_values[supported], axis=1)
    return policy


def optimality_residual(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> float:
    """Return ``||T V - V||_inf``, zero exactly when ``V`` is optimal."""
    return float(np.max(np.abs(optimality_backup(model, values, gamma) - values)))
