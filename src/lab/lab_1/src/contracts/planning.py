"""Planning contracts: dynamic-programming results and solver comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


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
