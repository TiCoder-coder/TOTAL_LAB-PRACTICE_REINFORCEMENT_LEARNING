"""Model-based MDP contracts: sampled transitions, empirical model and reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .runtime import RunMetadata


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
    """Sparse empirical MDP estimated from sampled transitions (CSR layout)."""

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
