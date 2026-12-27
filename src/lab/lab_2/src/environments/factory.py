"""Create and inspect independent FrozenLake environments."""

from __future__ import annotations

import platform
import sys
from importlib.metadata import PackageNotFoundError, version

import gymnasium as gym
from gymnasium.spaces import Discrete

from ...config.experiment_config import ExperimentConfig
from ..contracts import EnvironmentInfo


def get_runtime_report() -> dict[str, str | None]:
    report: dict[str, str | None] = {"python": platform.python_version(), "executable": sys.executable}
    for package in ("gymnasium", "numpy", "matplotlib", "ipykernel", "pytest"):
        try:
            report[package] = version(package)
        except PackageNotFoundError:
            report[package] = None
    return report


def make_env(config: ExperimentConfig) -> gym.Env:
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be ExperimentConfig")
    kwargs = {"map_name": config.map_name, "is_slippery": config.is_slippery}
    if config.max_episode_steps is not None:
        kwargs["max_episode_steps"] = config.max_episode_steps
    return gym.make(config.env_id, **kwargs)


def inspect_env(env: gym.Env) -> EnvironmentInfo:
    if env.spec is None or env.spec.id != "FrozenLake-v1":
        raise ValueError("expected FrozenLake-v1")
    if not isinstance(env.observation_space, Discrete) or not isinstance(env.action_space, Discrete):
        raise ValueError("FrozenLake must have discrete state and action spaces")
    base = env.unwrapped
    rows = tuple(bytes(row).decode("ascii") for row in base.desc)
    horizon = env.spec.max_episode_steps
    if horizon is None:
        raise ValueError("FrozenLake must have a time limit")
    return EnvironmentInfo(
        env_id=env.spec.id,
        map_rows=rows,
        n_states=int(env.observation_space.n),
        n_actions=int(env.action_space.n),
        action_labels=("left", "down", "right", "up"),
        is_slippery=bool(env.spec.kwargs["is_slippery"]),
        effective_horizon=int(horizon),
        reward_mode="default: +1 goal, 0 otherwise",
    )
