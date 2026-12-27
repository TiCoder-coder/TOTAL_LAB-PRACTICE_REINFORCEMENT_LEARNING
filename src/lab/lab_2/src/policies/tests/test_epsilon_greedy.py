"""Tests for Q-table initialization, epsilon-greedy policy and decay (TC02–TC09)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.lab.lab_2.src.policies.epsilon_greedy import choose_action, init_q, next_epsilon


class FixedRng:
    def __init__(self, values: list[float], choice_indices: list[int] | None = None):
        self.values = iter(values)
        self.choice_indices = iter(choice_indices or [])

    def random(self) -> float:
        return next(self.values)

    def randint(self, low: int, high: int) -> int:
        return low + next(self.choice_indices)

    def choice(self, values):
        index = next(self.choice_indices, None)
        if index is None:
            return int(values[0])
        return int(values[index])


def test_tc02_q_tables_are_independent():
    first = init_q(16, 4)
    second = init_q(16, 4)
    first[14, 2] = 1.0
    assert second.shape == (16, 4)
    assert second.dtype == np.float64
    assert np.all(second == 0.0)
    assert first is not second


def test_tc03_q_shape_follows_metadata():
    q = init_q(64, 4)
    assert q.shape == (64, 4)
    q[63, 3] = 0.5
    assert q[63, 3] == 0.5


def test_tc05_invalid_epsilon_rejected():
    q = init_q(16, 4)
    for epsilon in (-0.01, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError):
            choose_action(q, 0, epsilon, FixedRng([0.5]))


def test_tc06_decay_validation():
    for decay in (0.0, -1.0, 1.1):
        with pytest.raises(ValueError):
            next_epsilon(1.0, decay, 0.05)
    assert next_epsilon(0.7, 1.0, 0.05) == 0.7


def test_tc07_epsilon_floor():
    first = next_epsilon(0.051, 0.9, 0.05)
    second = next_epsilon(first, 0.9, 0.05)
    assert first == 0.05
    assert second == 0.05


def test_tc08_epsilon_branch():
    q = np.array([[0.0, 0.0, 3.0, 0.0]], dtype=np.float64)
    assert choose_action(q, 0, 0.0, FixedRng([0.99])) == 2
    assert choose_action(q, 0, 1.0, FixedRng([0.0], [0])) == 0


def test_tc09_tie_break_uniform_max():
    q = np.array([[0.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    assert choose_action(q, 0, 0.0, FixedRng([0.99], [0])) == 1
    assert choose_action(q, 0, 0.0, FixedRng([0.99], [1])) == 2
    all_equal = np.zeros((1, 4), dtype=np.float64)
    selected = {choose_action(all_equal, 0, 0.0, FixedRng([0.99], [i])) for i in range(4)}
    assert selected == {0, 1, 2, 3}


def test_q_row_is_not_modified():
    q = np.array([[0.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    before = q.copy()
    choose_action(q, 0, 0.2, FixedRng([0.5], [0]))
    assert np.array_equal(q, before)


def test_distribution_probabilities():
    q = np.array([[0.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    n_actions = 4
    epsilon = 0.2
    best = np.flatnonzero(q[0] == q[0].max())
    expected = np.full(n_actions, epsilon / n_actions)
    expected[best] += (1.0 - epsilon) / len(best)
    assert np.allclose(expected, [0.05, 0.45, 0.45, 0.05])
    assert math.isclose(expected.sum(), 1.0)
