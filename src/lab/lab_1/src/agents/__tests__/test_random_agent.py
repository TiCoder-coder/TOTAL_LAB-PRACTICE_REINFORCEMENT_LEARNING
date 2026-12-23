import numpy as np
import pytest

from src.lab.lab_1.src.agents.random_agent import RandomPolicy, make_random_policy


def test_random_policy_returns_actions_inside_range() -> None:
    policy = make_random_policy(3)
    rng = np.random.default_rng(0)
    actions = {policy(np.zeros(4), rng) for _ in range(200)}
    assert actions <= {0, 1, 2}


def test_random_policy_is_reproducible_with_same_seed() -> None:
    first = make_random_policy(5)
    second = make_random_policy(5)
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    assert [first(np.zeros(4), rng_a) for _ in range(20)] == [
        second(np.zeros(4), rng_b) for _ in range(20)
    ]


def test_random_policy_validates_construction() -> None:
    assert RandomPolicy(action_count=2).policy_id == "random"
    assert make_random_policy(2, policy_id="baseline").policy_id == "baseline"
    with pytest.raises(ValueError, match="action_count"):
        RandomPolicy(action_count=0)
    with pytest.raises(ValueError, match="action_count"):
        RandomPolicy(action_count=True)
    with pytest.raises(ValueError, match="policy_id"):
        RandomPolicy(action_count=2, policy_id="  ")
