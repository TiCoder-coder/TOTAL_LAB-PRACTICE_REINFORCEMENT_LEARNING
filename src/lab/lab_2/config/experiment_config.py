"""FrozenLake experiment settings and independent seed streams."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..src.contracts import SeedSchedule


@dataclass(frozen=True)
class ExperimentConfig:
    env_id: str = "FrozenLake-v1"
    map_name: str = "4x4"
    is_slippery: bool = True
    max_episode_steps: int | None = None
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_floor: float = 0.05
    decays: tuple[float, ...] = (0.999, 0.9999)
    training_episodes: int = 20_000
    evaluation_episodes: int = 1_000
    base_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    window: int = 500
    diagnostic_interval: int = 1_000
    tie_break: str = "uniform_max"
    bootstrap_on_timeout: bool = True

    def __post_init__(self) -> None:
        if self.env_id != "FrozenLake-v1" or self.map_name not in ("4x4", "8x8") or type(self.is_slippery) is not bool:
            raise ValueError("unsupported FrozenLake environment settings")
        for name in ("training_episodes", "evaluation_episodes", "window", "diagnostic_interval"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.window > self.training_episodes:
            raise ValueError("window exceeds training_episodes")
        if self.max_episode_steps is not None and (type(self.max_episode_steps) is not int or self.max_episode_steps <= 0):
            raise ValueError("max_episode_steps must be a positive integer or None")
        for name, low, high, strict_low in (("alpha", 0, 1, True), ("gamma", 0, 1, False), ("epsilon_start", 0, 1, False), ("epsilon_floor", 0, 1, False)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value > high or (value <= low if strict_low else value < low):
                raise ValueError(f"{name} outside valid range")
        if self.epsilon_floor > self.epsilon_start:
            raise ValueError("epsilon_floor exceeds epsilon_start")
        if not self.decays or len(set(self.decays)) != len(self.decays) or any(type(d) not in (int, float) or not isfinite(d) or d <= 0 or d > 1 for d in self.decays):
            raise ValueError("decays must be distinct values in (0, 1]")
        if not self.base_seeds or len(set(self.base_seeds)) != len(self.base_seeds) or any(type(seed) is not int or seed < 0 for seed in self.base_seeds):
            raise ValueError("base_seeds must be distinct nonnegative integers")
        if self.tie_break != "uniform_max" or type(self.bootstrap_on_timeout) is not bool:
            raise ValueError("unsupported policy settings")


def build_seed_schedule(base_seed: int, evaluation_episodes: int) -> SeedSchedule:
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    if type(evaluation_episodes) is not int or evaluation_episodes <= 0:
        raise ValueError("evaluation_episodes must be a positive integer")

    def stream(stream_id: int, size: int) -> tuple[int, ...]:
        sequence = np.random.SeedSequence([base_seed, stream_id])
        return tuple(int(seed) for seed in sequence.generate_state(size, dtype=np.uint32))

    return SeedSchedule(
        base_seed=base_seed,
        train_env_seed=stream(0, 1)[0],
        train_policy_seed=stream(1, 1)[0],
        eval_env_seeds=stream(2, evaluation_episodes),
        eval_policy_seeds=stream(3, evaluation_episodes),
    )
