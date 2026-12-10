from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..contracts import EmpiricalMDP


def _edge_rows(model: EmpiricalMDP) -> NDArray[np.int64]:
    return np.repeat(
        np.arange(model.num_states * model.num_actions, dtype=np.int64),
        np.diff(model.row_offsets),
    )


def _successor_expectations(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    edge_rows: NDArray[np.int64],
) -> NDArray[np.float64]:
    contributions = model.probabilities * values[model.successor_indices]
    sums = np.bincount(
        edge_rows,
        weights=contributions,
        minlength=model.num_states * model.num_actions,
    )
    return sums.reshape(model.num_states, model.num_actions)


def action_value(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    state: int,
    action: int,
    gamma: float,
) -> float:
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
    expectations = _successor_expectations(model, values, _edge_rows(model))
    q_values = np.full((model.num_states, model.num_actions), -np.inf, dtype=np.float64)
    q_values[model.known_action_mask] = (
        model.expected_rewards[model.known_action_mask]
        + gamma * expectations[model.known_action_mask]
    )
    return q_values


def optimality_backup(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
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
    expectations = _successor_expectations(model, values, _edge_rows(model))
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
    return float(np.max(np.abs(optimality_backup(model, values, gamma) - values)))
