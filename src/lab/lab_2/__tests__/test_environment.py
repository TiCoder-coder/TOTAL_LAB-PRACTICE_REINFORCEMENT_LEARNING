import gymnasium as gym
import pytest

from src.lab.lab_2.config.experiment_config import ExperimentConfig
from src.lab.lab_2.src.environments.factory import get_runtime_report, inspect_env, make_env


def test_independent_frozenlake_instances_and_metadata():
    first = make_env(ExperimentConfig())
    second = make_env(ExperimentConfig())
    try:
        assert first is not second
        info = inspect_env(first)
        assert info.n_states == 16 and info.n_actions == 4
        assert info.map_rows[0][0] == "S" and info.map_rows[-1][-1] == "G"
        assert info.is_slippery
        assert info.effective_horizon > 0
        state_a, _ = first.reset(seed=11)
        state_b, _ = second.reset(seed=11)
        assert state_a == state_b
        first.step(1)
        assert second.unwrapped.s == state_b
    finally:
        first.close()
        second.close()


def test_8x8_and_runtime_report():
    env = make_env(ExperimentConfig(map_name="8x8"))
    try:
        assert inspect_env(env).n_states == 64
    finally:
        env.close()
    report = get_runtime_report()
    assert report["gymnasium"] == gym.__version__
    assert report["executable"]
