"""Runtime and baseline contracts: metadata, versioning and random baseline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .episode import EpisodeResult, EpisodeSummary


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
    rolling_means: Mapping[str, "NDArray[np.floating[Any]]"]
    config_fingerprint: str
    run_metadata: RunMetadata


@dataclass(frozen=True)
class RuntimeReport:
    python_version: str
    python_executable: str
    expected_versions: Mapping[str, str]
    observed_versions: Mapping[str, str | None]
    version_mismatches: tuple[str, ...]
