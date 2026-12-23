"""Action-value computation ``Q(s, a) = R(s, a) + gamma * E[V(s')]``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ...contracts import EmpiricalMDP
from .expectations import edge_rows, successor_expectations


def action_value(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    state: int,
    action: int,
    gamma: float,
) -> float:
    """Return ``Q(state, action)`` for a single known state-action pair.

    Raises:
        ValueError: If the state or action index is out of range, or the pair
            was never visited in the sample used to estimate the model.
    """
    if state < 0 or state >= model.num_states:
        raise ValueError(f"state index {state} is outside [0, {model.num_states})")
    if action < 0 or action >= model.num_actions:
        raise ValueError(f"action index {action} is outside [0, {model.num_actions})")
    if not model.known_action_mask[state, action]:
        raise ValueError(f"action {action} is unknown at state {state}")
    row = state * model.num_actions + action
    start, stop = int(model.row_offsets[row]), int(model.row_offsets[row + 1])
    successors = model.successor_indices[start:stop]
    probabilities = model.probabilities[start:stop]
    continuation = float(np.dot(probabilities, values[successors]))
    return float(model.expected_rewards[state, action]) + gamma * continuation


def action_values(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
    """Return the full Q-table, with ``-inf`` for unvisited state-action pairs."""
    expectations = successor_expectations(model, values, edge_rows(model))
    q_values = np.full((model.num_states, model.num_actions), -np.inf, dtype=np.float64)
    q_values[model.known_action_mask] = (
        model.expected_rewards[model.known_action_mask]
        + gamma * expectations[model.known_action_mask]
    )
    return q_values
