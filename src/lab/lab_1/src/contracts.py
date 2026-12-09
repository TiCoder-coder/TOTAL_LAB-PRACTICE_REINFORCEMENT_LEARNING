from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray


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
