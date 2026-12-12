from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..contracts import (
    ComparisonResult,
    DPResult,
    EpisodeResult,
    EpisodeSummary,
    EvaluationResult,
    PlanningComparison,
    RunMetadata,
)


def summarize_episodes(episodes: Sequence[EpisodeResult]) -> EpisodeSummary:
    if not episodes:
        raise ValueError("episodes must contain at least one result")

    for episode in episodes:
        if isinstance(episode.episode_length, bool) or not isinstance(episode.episode_length, (int, np.integer)):
            raise ValueError("episode lengths must be integers")
        if int(episode.episode_length) < 0:
            raise ValueError("episode lengths must be finite and nonnegative")

    returns = np.asarray(
        [episode.episode_return for episode in episodes],
        dtype=np.float64,
    )
    lengths = np.asarray(
        [int(episode.episode_length) for episode in episodes],
        dtype=np.int64,
    )

    if not np.isfinite(returns).all():
        raise ValueError("episode returns must be finite")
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

    if vi_result.values.shape != pi_result.values.shape:
        raise ValueError("planning results must have matching value array shapes")
    if vi_result.policy.shape != pi_result.policy.shape:
        raise ValueError("planning results must have matching policy array shapes")

    max_value_difference = float(
        np.max(np.abs(vi_result.values - pi_result.values))
    ) if vi_result.values.size else 0.0
    policy_difference_count = int(
        np.count_nonzero(vi_result.policy != pi_result.policy)
    )
    agreed = max_value_difference <= tolerance
    faster = (
        "value_iteration"
        if vi_result.planning_time_seconds <= pi_result.planning_time_seconds
        else "policy_iteration"
    )

    vi_cpu = format_metric(vi_result.cpu_time_seconds)
    pi_cpu = format_metric(pi_result.cpu_time_seconds)
    vi_ram = format_metric(vi_result.peak_memory_bytes / 1024.0 if vi_result.peak_memory_bytes is not None else None, 1)
    pi_ram = format_metric(pi_result.peak_memory_bytes / 1024.0 if pi_result.peak_memory_bytes is not None else None, 1)

    metrics_table = (
        ("outer iterations", "NOT_APPLICABLE", str(pi_result.pi_outer_iterations)),
        ("vi sweeps", str(vi_result.vi_sweeps), "NOT_APPLICABLE"),
        ("inner evaluation sweeps", "NOT_APPLICABLE", str(pi_result.pi_inner_sweeps)),
        ("backup computations", str(vi_result.backup_count), str(pi_result.backup_count)),
        ("successor edge evaluations", str(vi_result.edge_evaluation_count), str(pi_result.edge_evaluation_count)),
        ("final optimality residual", f"{vi_result.final_optimality_residual:.3e}", f"{pi_result.final_optimality_residual:.3e}"),
        ("planning wall time (s)", f"{vi_result.planning_time_seconds:.4f}", f"{pi_result.planning_time_seconds:.4f}"),
        ("planning cpu time (s)", vi_cpu, pi_cpu),
        ("peak traced ram (KiB)", vi_ram, pi_ram),
        ("gpu time", "N/A", "N/A"),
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


def format_metric(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "NOT_APPLICABLE"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def summarize_evaluation(
    policy_id: str,
    episodes: Sequence[EpisodeResult],
    fallback_decisions: int | None,
    evaluation_seed_fingerprint: str,
    environment_fingerprint: str,
    policy_fingerprint: str,
    run_metadata: RunMetadata,
) -> EvaluationResult:
    summary = summarize_episodes(episodes)
    total_decisions = int(sum(episode.episode_length for episode in episodes))
    if fallback_decisions is None:
        fallback_frequency = None
    else:
        if fallback_decisions < 0:
            raise ValueError("fallback_decisions must be nonnegative")
        if total_decisions <= 0:
            raise ValueError("total decisions must be positive to compute fallback frequency")
        fallback_frequency = fallback_decisions / total_decisions
    return EvaluationResult(
        policy_id=policy_id,
        episodes=tuple(episodes),
        summary=summary,
        fallback_decisions=fallback_decisions,
        total_decisions=total_decisions,
        fallback_frequency=fallback_frequency,
        evaluation_seed_fingerprint=evaluation_seed_fingerprint,
        environment_fingerprint=environment_fingerprint,
        policy_fingerprint=policy_fingerprint,
        run_metadata=run_metadata,
    )


def build_comparison_table(
    evaluations: Sequence[EvaluationResult],
) -> tuple[tuple[str, str, str, str], ...]:
    if len(evaluations) != 3:
        raise ValueError("comparison table requires exactly three policy evaluations")
    headers = tuple(evaluation.policy_id for evaluation in evaluations)

    rows = [
        ("Evaluation episodes",) + (tuple(str(evaluation.summary.episode_count) for evaluation in evaluations)
        ),
        ("Mean return",) + (tuple(format_metric(evaluation.summary.mean_return) for evaluation in evaluations)
        ),
        ("Sample SD",) + (tuple(format_metric(evaluation.summary.std_return) for evaluation in evaluations)
        ),
        ("Median return",) + (tuple(format_metric(evaluation.summary.median_return) for evaluation in evaluations)
        ),
        ("Min return",) + (tuple(format_metric(evaluation.summary.min_return) for evaluation in evaluations)
        ),
        ("Max return",) + (tuple(format_metric(evaluation.summary.max_return) for evaluation in evaluations)
        ),
        ("Mean episode length",) + (tuple(format_metric(evaluation.summary.mean_length) for evaluation in evaluations)
        ),
        ("Termination count",) + (tuple(str(sum(1 for episode in evaluation.episodes if episode.terminated)) for evaluation in evaluations)
        ),
        ("Truncation count",) + (tuple(str(sum(1 for episode in evaluation.episodes if episode.truncated)) for evaluation in evaluations)
        ),
        ("Fallback frequency",) + (tuple(format_metric(evaluation.fallback_frequency) for evaluation in evaluations)
        ),
    ]
    table_headers = ("Metric", headers[0], headers[1], headers[2])
    return (table_headers, tuple(rows))


def comparison_summary(evaluations: Sequence[EvaluationResult]) -> dict[str, float]:
    if len(evaluations) != 3:
        raise ValueError("comparison summary requires exactly three policy evaluations")
    means = {evaluation.policy_id: evaluation.summary.mean_return for evaluation in evaluations}
    baseline_eval = evaluations[0]
    baseline_mean = baseline_eval.summary.mean_return
    first_solver = evaluations[1]
    second_solver = evaluations[2]
    best_policy = max(means, key=lambda policy_id: means[policy_id])
    summary = {
        "best_mean_return": means[best_policy],
        "worst_mean_return": min(means.values()),
        "mean_return_spread": max(means.values()) - min(means.values()),
        f"{first_solver.policy_id}_minus_{second_solver.policy_id}": (
            first_solver.summary.mean_return - second_solver.summary.mean_return
        ),
        f"{first_solver.policy_id}_minus_{baseline_eval.policy_id}": (
            first_solver.summary.mean_return - baseline_mean
        ),
        f"{second_solver.policy_id}_minus_{baseline_eval.policy_id}": (
            second_solver.summary.mean_return - baseline_mean
        ),
    }
    if baseline_mean != 0.0:
        summary[f"{first_solver.policy_id}_improvement_percent"] = (
            (first_solver.summary.mean_return - baseline_mean) / baseline_mean * 100.0
        )
        summary[f"{second_solver.policy_id}_improvement_percent"] = (
            (second_solver.summary.mean_return - baseline_mean) / baseline_mean * 100.0
        )
    return summary


def assemble_comparison(
    evaluations: Sequence[EvaluationResult],
    environment_id: str,
    evaluation_config_fingerprint: str,
    protocol_fingerprint: str,
    run_metadata: RunMetadata,
) -> ComparisonResult:
    return ComparisonResult(
        evaluations=tuple(evaluations),
        metrics_table=build_comparison_table(evaluations),
        comparison_summary=comparison_summary(evaluations),
        protocol_fingerprint=protocol_fingerprint,
        environment_id=environment_id,
        evaluation_config_fingerprint=evaluation_config_fingerprint,
        run_metadata=run_metadata,
    )
