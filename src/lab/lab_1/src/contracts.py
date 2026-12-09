from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import Generator
    from numpy.typing import NDArray

Observation: TypeAlias = "NDArray[np.floating[Any]]"


class Policy(Protocol):
    policy_id: str

    def __call__(self, observation: Observation, rng: Generator) -> int:
        ...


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


TransitionSink: TypeAlias = Callable[[RawTransition], None]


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


@dataclass(frozen=True)
class RunMetadata:
    run_id: str
    timestamp: str
    python_version: str
    library_versions: Mapping[str, str | None]
    configuration: Mapping[str, object]
    configuration_fingerprint: str
    seed_streams: Mapping[str, tuple[int, ...]]
    environment_ids: tuple[str, ...]
    execution_status: str
    stop_reason: str | None
    source_revision: str | None


@dataclass(frozen=True)
class BaselineConfig:
    episodes_per_environment: int = 100
    rolling_window: int = 10
    seed_stream_name: str = "baseline"
    policy_id: str = "random"

    def __post_init__(self) -> None:
        if (
            type(self.episodes_per_environment) is not int
            or self.episodes_per_environment < 2
        ):
            raise ValueError(
                "episodes_per_environment must be an integer of at least 2 "
                "for sample standard deviation"
            )
        if type(self.rolling_window) is not int or self.rolling_window <= 0:
            raise ValueError("rolling_window must be a positive integer")
        if not isinstance(self.seed_stream_name, str) or not self.seed_stream_name.strip():
            raise ValueError("seed_stream_name must be a nonblank string")
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a nonblank string")


@dataclass(frozen=True)
class BaselineResult:
    episodes: tuple[EpisodeResult, ...]
    summaries: Mapping[str, EpisodeSummary]
    rolling_means: Mapping[str, NDArray[np.floating[Any]]]
    config_fingerprint: str
    run_metadata: RunMetadata


@dataclass(frozen=True)
class RuntimeReport:
    python_version: str
    python_executable: str
    expected_versions: Mapping[str, str]
    observed_versions: Mapping[str, str | None]
    version_mismatches: tuple[str, ...]


@dataclass(frozen=True)
class EnvironmentInfo:
    env_id: str
    gymnasium_version: str
    observation_shape: tuple[int, ...]
    observation_dtype: str
    observation_low: NDArray
    observation_high: NDArray
    observation_names: tuple[str, ...]
    observation_units: tuple[str, ...]
    action_count: int
    action_descriptions: tuple[str, ...]
    reward_rule: str
    termination_rule: str
    truncation_rule: str
    max_episode_steps: int
    wrapper_names: tuple[str, ...]
    environment_options: Mapping[str, object]
