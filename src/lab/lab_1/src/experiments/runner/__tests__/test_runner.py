import numpy as np
import pytest

from gymnasium import spaces

from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.contracts import EpisodeSeeds, SeedSchedule
from src.lab.lab_1.src.experiments.runner import run_episode, run_episodes
from src.lab.lab_1.src.experiments.runner.validation import (
    fallback_count,
    observation_snapshot,
    policy_id,
    validate_seeds,
)


class _FakeSpec:
    id = "FakeEnv-v0"


class _FakeEnv:
    """Minimal Gymnasium-like env: observation increments, terminates after N steps."""

    def __init__(self, horizon: int = 3) -> None:
        self.action_space = spaces.Discrete(2)
        self.spec = _FakeSpec()
        self.horizon = horizon
        self.steps = 0
        self.closed = False

    def reset(self, seed=None):
        self.steps = 0
        return np.zeros(4, dtype=np.float64), {}

    def step(self, action):
        self.steps += 1
        terminated = self.steps >= self.horizon
        return np.full(4, float(self.steps)), 1.0, terminated, False, {}

    def close(self) -> None:
        self.closed = True


class _FixedPolicy:
    policy_id = "fixed"

    def __init__(self, action: int = 0) -> None:
        self.action = action

    def __call__(self, observation, rng) -> int:
        return self.action


class _BadPolicy(_FixedPolicy):
    def __call__(self, observation, rng):
        return True


class _OutOfRangePolicy(_FixedPolicy):
    def __call__(self, observation, rng):
        return 99


def test_run_episode_collects_return_length_and_transitions() -> None:
    env = _FakeEnv(horizon=3)
    transitions = []
    result = run_episode(env, _FixedPolicy(), EpisodeSeeds(1, 2), 0, transitions.append)
    assert result.episode_return == pytest.approx(3.0)
    assert result.episode_length == 3
    assert result.terminated is True
    assert result.truncated is False
    assert result.policy_id == "fixed"
    assert result.env_id == "FakeEnv-v0"
    assert [t.step_index for t in transitions] == [0, 1, 2]
    assert all(t.terminated is False for t in transitions[:-1])
    assert transitions[-1].terminated is True


def test_run_episode_is_reproducible() -> None:
    first = run_episode(_FakeEnv(), _FixedPolicy(), EpisodeSeeds(5, 6), 0)
    second = run_episode(_FakeEnv(), _FixedPolicy(), EpisodeSeeds(5, 6), 0)
    assert first == second


def test_run_episode_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="episode_index"):
        run_episode(_FakeEnv(), _FixedPolicy(), EpisodeSeeds(1, 2), -1)
    with pytest.raises(ValueError, match="reset_seed"):
        run_episode(_FakeEnv(), _FixedPolicy(), EpisodeSeeds(-1, 2), 0)
    with pytest.raises(ValueError, match="integer action"):
        run_episode(_FakeEnv(), _BadPolicy(), EpisodeSeeds(1, 2), 0)
    with pytest.raises(ValueError, match="invalid action"):
        run_episode(_FakeEnv(), _OutOfRangePolicy(), EpisodeSeeds(1, 2), 0)


def test_run_episodes_validates_schedule_before_creating_env() -> None:
    config = EnvironmentConfig()
    policy = _FixedPolicy()
    with pytest.raises(ValueError, match="environment_id"):
        run_episodes(
            "CartPole-v1",
            policy,
            config,
            SeedSchedule("Other-v0", "fixed", "stream", (EpisodeSeeds(1, 2),)),
        )
    with pytest.raises(ValueError, match="policy_id"):
        run_episodes(
            "CartPole-v1",
            policy,
            config,
            SeedSchedule("CartPole-v1", "other", "stream", (EpisodeSeeds(1, 2),)),
        )
    with pytest.raises(ValueError, match="at least one episode"):
        run_episodes(
            "CartPole-v1",
            policy,
            config,
            SeedSchedule("CartPole-v1", "fixed", "stream", ()),
        )


def test_validation_helpers() -> None:
    validate_seeds(EpisodeSeeds(0, 0))
    with pytest.raises(ValueError):
        validate_seeds(EpisodeSeeds(True, 0))
    assert policy_id(_FixedPolicy()) == "fixed"
    with pytest.raises(ValueError):
        policy_id(object())
    assert fallback_count(_FixedPolicy()) is None
    snapshot = observation_snapshot(np.arange(3))
    assert snapshot.tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        observation_snapshot(np.array([np.nan, 0.0]))
    with pytest.raises(ValueError):
        observation_snapshot(np.zeros((2, 2)))
