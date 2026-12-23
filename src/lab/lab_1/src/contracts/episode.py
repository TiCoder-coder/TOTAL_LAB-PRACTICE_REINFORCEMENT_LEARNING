"""Episode-level contracts: seeds, raw transitions and per-episode results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .common import Observation

if TYPE_CHECKING:
    TransitionSink = Callable[[RawTransition], None]


@dataclass(frozen=True)
class EpisodeSeeds:
    reset_seed: int
    action_seed: int


@dataclass(frozen=True)
class SeedSchedule:
    environment_id: str
    policy_id: str
    stream_name: str
    episode_seeds: tuple[EpisodeSeeds, ...]


@dataclass(frozen=True)
class RawTransition:
    env_id: str
    policy_id: str
    episode_index: int
    step_index: int
    observation: Observation
    action: int
    reward: float
    next_observation: Observation
    terminated: bool
    truncated: bool
    reset_seed: int
    action_seed: int


TransitionSink = Callable[[RawTransition], None]


@dataclass(frozen=True)
class EpisodeResult:
    env_id: str
    policy_id: str
    episode_index: int
    reset_seed: int
    action_seed: int
    episode_return: float
    episode_length: int
    terminated: bool
    truncated: bool
    fallback_steps: int | None


@dataclass(frozen=True)
class EpisodeSummary:
    episode_count: int
    mean_return: float
    std_return: float
    median_return: float
    min_return: float
    max_return: float
    mean_length: float
    std_length: float
    min_length: int
    max_length: int
