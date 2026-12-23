"""Successor-state expectations over the sparse empirical transition model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ...contracts import EmpiricalMDP


def edge_rows(model: EmpiricalMDP) -> NDArray[np.int64]:
    """Return the flattened ``(state, action)`` row index for every stored edge.

    ``row_offsets`` is a CSR-style index, so repeating each row index by its
    edge count yields one row label per probability/successor entry.
    """
    return np.repeat(
        np.arange(model.num_states * model.num_actions, dtype=np.int64),
        np.diff(model.row_offsets),
    )


def successor_expectations(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    rows: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Compute ``sum_s' P(s' | s, a) * V(s')`` for every ``(state, action)``.

    Args:
        model: Empirical MDP holding probabilities and successor indices.
        values: State values with the terminal entry at ``model.terminal_index``.
        rows: Row label per stored edge, as produced by :func:`edge_rows`.

    Returns:
        Array of shape ``(num_states, num_actions)``.
    """
    contributions = model.probabilities * values[model.successor_indices]
    sums = np.bincount(
        rows,
        weights=contributions,
        minlength=model.num_states * model.num_actions,
    )
    return sums.reshape(model.num_states, model.num_actions)
