"""Shared, dependency-free data contracts for the FrozenLake lab."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

import numpy as np


def _index(name: str, value: int, bound: int | None = None) -> None:
    if type(value) is not int or value < 0 or (bound is not None and value >= bound):
        raise ValueError(f"{name} is outside its valid index range")


def _finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class EnvironmentInfo:
    env_id: str
    map_rows: tuple[str, ...]
    n_states: int
    n_actions: int
    action_labels: tuple[str, ...]
    is_slippery: bool
    effective_horizon: int
    reward_mode: str

    def __post_init__(self) -> None:
        if not self.env_id or not self.map_rows or len({len(row) for row in self.map_rows}) != 1:
            raise ValueError("invalid environment map")
        if any(set(row) - set("SFHG") for row in self.map_rows):
            raise ValueError("map_rows contains unknown tiles")
        if self.n_states != len(self.map_rows) * len(self.map_rows[0]) or self.n_actions != len(self.action_labels):
            raise ValueError("environment dimensions disagree with map and actions")
        if self.map_rows[0].count("S") + sum(row.count("S") for row in self.map_rows[1:]) != 1:
            raise ValueError("map must contain one start")
        if sum(row.count("G") for row in self.map_rows) != 1:
            raise ValueError("map must contain one goal")
        if type(self.effective_horizon) is not int or self.effective_horizon <= 0:
            raise ValueError("effective_horizon must be positive")
        if type(self.is_slippery) is not bool or not self.reward_mode:
            raise ValueError("invalid environment settings")


@dataclass(frozen=True)
class SeedSchedule:
    base_seed: int
    train_env_seed: int
    train_policy_seed: int
    eval_env_seeds: tuple[int, ...]
    eval_policy_seeds: tuple[int, ...]
    derivation_version: str = "seed-v1"

    def __post_init__(self) -> None:
        for name in ("base_seed", "train_env_seed", "train_policy_seed"):
            _index(name, getattr(self, name))
        if not self.eval_env_seeds or len(self.eval_env_seeds) != len(self.eval_policy_seeds):
            raise ValueError("evaluation seed arrays must have the same nonzero length")
        for values in (self.eval_env_seeds, self.eval_policy_seeds):
            for value in values:
                _index("evaluation seed", value)
        if self.derivation_version != "seed-v1":
            raise ValueError("unsupported seed derivation")


@dataclass(frozen=True)
class RunKey:
    algorithm: Literal["q_learning", "sarsa"]
    decay_id: str
    base_seed: int

    def __post_init__(self) -> None:
        if self.algorithm not in ("q_learning", "sarsa"):
            raise ValueError("unknown algorithm")
        try:
            decay = float(self.decay_id)
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid decay_id") from exc
        if not isfinite(decay) or not 0 < decay <= 1 or format(decay, ".15g") != self.decay_id:
            raise ValueError("decay_id must be canonical")
        _index("base_seed", self.base_seed)


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    reward: float
    next_state: int
    terminated: bool
    truncated: bool

    def validate(self, n_states: int, n_actions: int) -> None:
        _index("state", self.state, n_states)
        _index("action", self.action, n_actions)
        _index("next_state", self.next_state, n_states)
        _finite("reward", self.reward)
        if type(self.terminated) is not bool or type(self.truncated) is not bool:
            raise ValueError("termination flags must be bool")


@dataclass(frozen=True)
class UpdateTrace:
    transition: Transition
    next_action: int | None
    old_q: float
    bootstrap_value: float
    target: float
    td_error: float
    new_q: float


@dataclass(frozen=True)
class EpisodeResult:
    episode: int
    reward_sum: float
    steps: int
    terminated: bool
    truncated: bool
    outcome: Literal["goal", "hole", "timeout"]

    def __post_init__(self) -> None:
        if type(self.episode) is not int or self.episode <= 0 or type(self.steps) is not int or self.steps <= 0:
            raise ValueError("episode and steps must be positive integers")
        _finite("reward_sum", self.reward_sum)
        if type(self.terminated) is not bool or type(self.truncated) is not bool:
            raise ValueError("termination flags must be bool")
        expected = "goal" if self.terminated and self.reward_sum == 1 else "hole" if self.terminated and self.reward_sum == 0 else "timeout" if self.truncated and not self.terminated and self.reward_sum == 0 else None
        if self.outcome != expected:
            raise ValueError("outcome disagrees with terminal flags or default reward")


@dataclass(frozen=True)
class TrainingRow:
    run_key: RunKey
    result: EpisodeResult
    epsilon_used: float


@dataclass(frozen=True)
class QDiagnostic:
    episode: int
    q_snapshot: np.ndarray
    max_abs_delta: float
    visits: np.ndarray
    distinct_pairs: int

    def __post_init__(self) -> None:
        if type(self.episode) is not int or self.episode <= 0 or self.q_snapshot.ndim != 2 or self.visits.shape != self.q_snapshot.shape:
            raise ValueError("invalid Q diagnostic shape or episode")
        if not np.isfinite(self.q_snapshot).all() or np.any(self.visits < 0) or not np.issubdtype(self.visits.dtype, np.integer):
            raise ValueError("invalid Q diagnostic arrays")
        _finite("max_abs_delta", self.max_abs_delta)
        if self.max_abs_delta < 0 or self.distinct_pairs != int(np.count_nonzero(self.visits)):
            raise ValueError("invalid Q diagnostic counts")
        q_copy = np.array(self.q_snapshot, dtype=np.float64, copy=True)
        visits_copy = np.array(self.visits, dtype=np.int64, copy=True)
        q_copy.setflags(write=False)
        visits_copy.setflags(write=False)
        object.__setattr__(self, "q_snapshot", q_copy)
        object.__setattr__(self, "visits", visits_copy)


@dataclass(frozen=True)
class TrainingResult:
    run_key: RunKey
    config: Any
    seeds: SeedSchedule
    q_table: np.ndarray
    history: tuple[TrainingRow, ...]
    q_diagnostics: tuple[QDiagnostic, ...]

    def __post_init__(self) -> None:
        if self.run_key.base_seed != self.seeds.base_seed or self.q_table.ndim != 2 or not np.isfinite(self.q_table).all():
            raise ValueError("training result key or Q-table mismatch")
        if self.q_diagnostics and (self.q_diagnostics[-1].q_snapshot.shape != self.q_table.shape or not np.array_equal(self.q_diagnostics[-1].q_snapshot, self.q_table)):
            raise ValueError("final Q diagnostic does not match Q-table")
        if any(row.run_key != self.run_key or row.result.episode != i for i, row in enumerate(self.history, 1)):
            raise ValueError("training history key or episode mismatch")


@dataclass(frozen=True)
class EvaluationRow:
    run_key: RunKey
    eval_index: int
    env_seed: int
    policy_seed: int
    result: EpisodeResult


@dataclass(frozen=True)
class CurveSeries:
    run_key: RunKey
    window: int
    ending_episodes: tuple[int, ...]
    win_rates: tuple[float, ...]


@dataclass(frozen=True)
class RunSummary:
    key: RunKey
    phase: str
    first_episode: int
    last_episode: int
    episodes: int
    reward_sum: float
    goals: int
    holes: int
    timeouts: int
    mean_steps: float

    def __post_init__(self) -> None:
        if self.first_episode <= 0 or self.last_episode < self.first_episode or self.episodes != self.last_episode - self.first_episode + 1:
            raise ValueError("invalid summary interval")
        if min(self.goals, self.holes, self.timeouts) < 0 or self.goals + self.holes + self.timeouts != self.episodes:
            raise ValueError("summary outcomes do not cover episodes")
        if self.reward_sum != self.goals:
            raise ValueError("default reward sum must match goals")
        _finite("mean_steps", self.mean_steps)


@dataclass(frozen=True)
class RunManifest:
    schema_version: str
    source_revision: str
    working_tree_state: str
    runtime_versions: dict[str, str]
    config: Any
    environment: EnvironmentInfo
    seed_schedules: dict[int, SeedSchedule]
    artifacts: dict[RunKey, dict[str, str]]
    run_keys: tuple[RunKey, ...]
    status: Literal["partial", "complete"]
