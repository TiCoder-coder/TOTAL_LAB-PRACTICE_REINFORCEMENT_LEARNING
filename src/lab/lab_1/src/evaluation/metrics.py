from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..contracts import (
    DPResult,
    EpisodeResult,
    EpisodeSummary,
    PlanningComparison,
)


def summarize_episodes(episodes: Sequence[EpisodeResult]) -> EpisodeSummary:
    if not episodes:
        raise ValueError("episodes must contain at least one result")

    returns = np.asarray(
        [episode.episode_return for episode in episodes],
        dtype=np.float64,
    )
    lengths = np.asarray(
        [episode.episode_length for episode in episodes],
        dtype=np.float64,
    )

    if not np.isfinite(returns).all():
        raise ValueError("episode returns must be finite")
    if not np.isfinite(lengths).all() or (lengths < 0).any():
        raise ValueError("episode lengths must be finite and nonnegative")
    if len(episodes) < 2:
        raise ValueError("at least two episodes are required for sample standard deviation")

    return EpisodeSummary(
        episode_count=len(episodes),
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns, ddof=1)),
        median_return=float(np.median(returns)),
        min_return=float(np.min(returns)),
        max_return=float(np.max(returns)),
        mean_length=float(np.mean(lengths)),
        std_length=float(np.std(lengths, ddof=1)),
        min_length=int(np.min(lengths)),
        max_length=int(np.max(lengths)),
    )


def rolling_mean(
    values: NDArray[np.floating],
    window: int,
) -> NDArray[np.float64]:
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")

    numeric_values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError("values must be finite")
    if numeric_values.size == 0:
        return np.empty(0, dtype=np.float64)

    indices = np.arange(numeric_values.size)
    starts = np.maximum(indices - window + 1, 0)
    cumulative = np.cumsum(numeric_values)
    sums = cumulative.copy()
    has_previous = starts > 0
    sums[has_previous] -= cumulative[starts[has_previous] - 1]
    counts = indices - starts + 1
    return sums / counts

def compare_planning_results(
    vi_result: DPResult,
    pi_result: DPResult,
    tolerance: float = 1e-6,
) -> PlanningComparison:
    if vi_result.model_fingerprint != pi_result.model_fingerprint:
        raise ValueError("planning results must share the same model fingerprint")
    if vi_result.spec_fingerprint != pi_result.spec_fingerprint:
        raise ValueError("planning results must share the same specification fingerprint")
    if vi_result.gamma != pi_result.gamma:
        raise ValueError("planning results must share the same gamma")

    shared = min(vi_result.values.size, pi_result.values.size)
    max_value_difference = float(
        np.max(np.abs(vi_result.values[:shared] - pi_result.values[:shared]))
    ) if shared else 0.0
    policy_length = min(vi_result.policy.size, pi_result.policy.size)
    policy_difference_count = int(
        np.count_nonzero(vi_result.policy[:policy_length] != pi_result.policy[:policy_length])
    )
    agreed = max_value_difference <= tolerance
    faster = (
        "value_iteration"
        if vi_result.planning_time_seconds <= pi_result.planning_time_seconds
        else "policy_iteration"
    )

    metrics_table = (
        ("outer iterations", "NOT_APPLICABLE", str(pi_result.pi_outer_iterations)),
        ("vi sweeps", str(vi_result.vi_sweeps), "NOT_APPLICABLE"),
        ("inner evaluation sweeps", "NOT_APPLICABLE", str(pi_result.pi_inner_sweeps)),
        ("backup computations", str(vi_result.backup_count), str(pi_result.backup_count)),
        ("successor edge evaluations", str(vi_result.edge_evaluation_count), str(pi_result.edge_evaluation_count)),
        ("final optimality residual", f"{vi_result.final_optimality_residual:.3e}", f"{pi_result.final_optimality_residual:.3e}"),
        ("planning wall time (s)", f"{vi_result.planning_time_seconds:.4f}", f"{pi_result.planning_time_seconds:.4f}"),
        ("convergence flag", str(vi_result.converged), str(pi_result.converged)),
        ("stop reason", vi_result.stop_reason, pi_result.stop_reason),
    )

    return PlanningComparison(
        vi_result=vi_result,
        pi_result=pi_result,
        max_value_difference=max_value_difference,
        policy_difference_count=policy_difference_count,
        agreed_within_tolerance=agreed,
        faster_algorithm=faster,
        metrics_table=metrics_table,
    )
