"""Aggregation of per-policy evaluations into a comparison result."""

from __future__ import annotations

from collections.abc import Sequence

from ...contracts import ComparisonResult, EvaluationResult, RunMetadata

from .episode_metrics import summarize_episodes
from .formatting import format_metric


def summarize_evaluation(
    policy_id: str,
    episodes: Sequence[object],
    fallback_decisions: int | None,
    evaluation_seed_fingerprint: str,
    environment_fingerprint: str,
    policy_fingerprint: str,
    run_metadata: RunMetadata,
):
    """Summarize one policy's episodes, including fallback frequency.

    Raises:
        ValueError: If ``fallback_decisions`` is negative or the episodes have
            no decisions to divide by.
    """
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
    """Render the metrics table for exactly three policy evaluations."""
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
    """Compute pairwise mean-return differences for exactly three policies.

    The first evaluation is treated as the baseline; improvement percentages
    are omitted when the baseline mean return is zero.
    """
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
    """Bundle evaluations, table and summary into a :class:`ComparisonResult`."""
    return ComparisonResult(
        evaluations=tuple(evaluations),
        metrics_table=build_comparison_table(evaluations),
        comparison_summary=comparison_summary(evaluations),
        protocol_fingerprint=protocol_fingerprint,
        environment_id=environment_id,
        evaluation_config_fingerprint=evaluation_config_fingerprint,
        run_metadata=run_metadata,
    )
