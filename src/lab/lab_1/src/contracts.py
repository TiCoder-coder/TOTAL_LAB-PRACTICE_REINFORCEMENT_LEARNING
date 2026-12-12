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
class TransitionRecord:
    state_index: int
    action_index: int
    reward: float
    next_state_index: int
    terminated: bool
    truncated: bool
    episode_index: int
    step_index: int
    sample_id: int


@dataclass(frozen=True)
class CoverageDiagnostics:
    total_transitions: int
    unique_ordinary_states: int
    unique_state_action_pairs: int
    successor_edges: int
    min_visits_per_known_pair: int
    median_visits_per_known_pair: float
    max_visits_per_known_pair: int
    natural_terminations: int
    truncations: int
    clipped_per_dimension: tuple[int, int, int, int]
    clipping_rate_per_dimension: tuple[float, float, float, float]
    unsupported_state_percentage: float
    checkpoint_coverage: tuple[tuple[int, int, int, int], ...]


@dataclass(frozen=True)
class SamplingResult:
    transitions: tuple[TransitionRecord, ...]
    coverage: CoverageDiagnostics
    spec_fingerprint: str
    environment_id: str
    sample_cap: int
    collection_cutoff: bool
    run_metadata: RunMetadata


@dataclass(frozen=True)
class EmpiricalMDP:
    num_states: int
    num_actions: int
    terminal_index: int
    row_offsets: NDArray[np.int64]
    successor_indices: NDArray[np.int64]
    probabilities: NDArray[np.float64]
    transition_counts: NDArray[np.int64]
    visit_counts: NDArray[np.int64]
    expected_rewards: NDArray[np.float64]
    known_action_mask: NDArray[np.bool_]
    spec_fingerprint: str
    environment_fingerprint: str
    model_fingerprint: str
    sampling_metadata: RunMetadata


@dataclass(frozen=True)
class ModelValidationReport:
    is_valid: bool
    known_row_count: int
    unknown_row_count: int
    max_row_sum_error: float
    count_conservation_error: int
    issues: tuple[str, ...]


@dataclass(frozen=True)
class ModelPredictionReport:
    heldout_transitions: int
    covered_pairs: int
    covered_pair_rate: float
    successor_support_hits: int
    successor_support_rate: float
    mean_assigned_probability: float
    mean_reward_absolute_error: float
    unsupported_observations: tuple[str, ...]


@dataclass(frozen=True)
class DPResult:
    algorithm_id: str
    values: NDArray[np.float64]
    policy: NDArray[np.int64]
    converged: bool
    stop_reason: str
    residual_history: NDArray[np.float64]
    final_optimality_residual: float
    vi_sweeps: int | None
    pi_outer_iterations: int | None
    pi_inner_sweeps: int | None
    policy_change_history: NDArray[np.int64]
    backup_count: int
    edge_evaluation_count: int
    planning_time_seconds: float
    model_fingerprint: str
    spec_fingerprint: str
    configuration_fingerprint: str
    gamma: float
    cpu_time_seconds: float | None = None
    peak_memory_bytes: int | None = None
    gpu_time_seconds: float | None = None
    values_policy_consistent: bool = True


@dataclass(frozen=True)
class PlanningComparison:
    vi_result: DPResult
    pi_result: DPResult
    max_value_difference: float
    policy_difference_count: int
    agreed_within_tolerance: bool
    faster_algorithm: str
    metrics_table: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class EvaluationResult:
    policy_id: str
    episodes: tuple[EpisodeResult, ...]
    summary: EpisodeSummary
    fallback_decisions: int | None
    total_decisions: int
    fallback_frequency: float | None
    evaluation_seed_fingerprint: str
    environment_fingerprint: str
    policy_fingerprint: str
    run_metadata: RunMetadata


@dataclass(frozen=True)
class ComparisonResult:
    evaluations: tuple[EvaluationResult, ...]
    metrics_table: tuple[tuple[str, str, str, str], ...]
    comparison_summary: Mapping[str, float]
    protocol_fingerprint: str
    environment_id: str
    evaluation_config_fingerprint: str
    run_metadata: RunMetadata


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
