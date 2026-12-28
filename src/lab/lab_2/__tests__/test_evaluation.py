from types import SimpleNamespace

import numpy as np
import pytest

from src.lab.lab_2.config.experiment_config import build_seed_schedule
from src.lab.lab_2.src.evaluation.evaluate import evaluate_greedy


class OneStep:
    observation_space = SimpleNamespace(n=1)
    action_space = SimpleNamespace(n=4)

    def __init__(self):
        self.actions = []

    def reset(self, seed):
        return 0, {}

    def step(self, action):
        self.actions.append(action)
        i = len(self.actions) % 3
        return 0, float(i == 1), i != 0, True, {}


def test_greedy_ties_outcomes_and_immutable_q():
    env = OneStep()
    seeds = build_seed_schedule(0, 30)
    q = np.array([[0., 1., 0., 1.]])
    before = q.copy()
    rows = evaluate_greedy(env, q, seeds)
    assert [r.outcome for r in rows] == ["goal", "hole", "timeout"] * 10
    assert set(env.actions) == {1, 3}
    other = OneStep()
    assert evaluate_greedy(other, q, seeds) == rows
    assert env.actions == other.actions
    np.testing.assert_array_equal(q, before)


@pytest.mark.parametrize("q", [np.zeros((2, 4)), np.full((1, 4), np.nan)])
def test_invalid_q(q):
    with pytest.raises(ValueError):
        evaluate_greedy(OneStep(), q, build_seed_schedule(0, 2))
