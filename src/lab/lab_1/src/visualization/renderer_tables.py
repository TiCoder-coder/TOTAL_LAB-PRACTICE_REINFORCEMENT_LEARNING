"""Renderers for planning, evaluation and baseline result tables."""

from __future__ import annotations

from ..contracts import BaselineResult
from .renderer_style import _NOTEBOOK_CSS, _html_text


def render_value_iteration_result(result: object) -> str:
    """Render Value Iteration diagnostics in a compact two-column table."""

    rows = (
        ("Converged", result.converged),
        ("Stop reason", result.stop_reason),
        ("VI sweeps", result.vi_sweeps),
        ("Final optimality residual", f"{result.final_optimality_residual:.6e}"),
        ("Planning time (s)", f"{result.planning_time_seconds:.3f}"),
    )
    table_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in rows
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Value Iteration result</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-compact-table'>"
        + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
        + f"<tbody>{table_rows}</tbody></table></div>"
        + "</section>"
    )


def render_policy_iteration_result(result: object) -> str:
    """Render Policy Iteration diagnostics in a compact two-column table."""

    rows = (
        ("Converged", result.converged),
        ("Stop reason", result.stop_reason),
        ("Outer iterations", result.pi_outer_iterations),
        ("Inner evaluation sweeps", result.pi_inner_sweeps),
        ("Final optimality residual", f"{result.final_optimality_residual:.6e}"),
        ("Planning time (s)", f"{result.planning_time_seconds:.4f}"),
    )
    table_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in rows
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Policy Iteration result</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-compact-table'>"
        + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
        + f"<tbody>{table_rows}</tbody></table></div>"
        + "</section>"
    )


def render_evaluation_config(config: object) -> str:
    """Render evaluation protocol configuration as a compact table."""

    rows = (
        ("Environment", config.env_id),
        ("Episodes per policy", config.episodes_per_policy),
        ("Seed stream", config.seed_stream_name),
        ("Policy IDs", ", ".join(config.policy_ids)),
        ("Fallback strategy", config.fallback_strategy),
        ("Rolling window", config.rolling_window),
        ("Comparison tolerance", config.comparison_tolerance),
    )
    table_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in rows
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Evaluation configuration</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-compact-table'>"
        + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
        + f"<tbody>{table_rows}</tbody></table></div>"
        + "</section>"
    )


def render_evaluation_identity(result: object) -> str:
    """Render evaluation run identity as a compact table."""

    policies = ", ".join(evaluation.policy_id for evaluation in result.evaluations)
    rows = (
        ("Environment", result.environment_id),
        ("Protocol fingerprint", result.protocol_fingerprint[:16]),
        ("Evaluation config fingerprint", result.evaluation_config_fingerprint[:16]),
        ("Policies", policies),
    )
    table_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in rows
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Evaluation run identity</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-compact-table'>"
        + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
        + f"<tbody>{table_rows}</tbody></table></div>"
        + "</section>"
    )


def render_fallback_diagnostics(result: object) -> str:
    """Render rollout fallback diagnostics without exposing seed dumps."""

    rows = "".join(
        "<tr>"
        f"<td>{_html_text(evaluation.policy_id)}</td>"
        f"<td>{_html_text(evaluation.fallback_decisions if evaluation.fallback_decisions is not None else 'N/A')}</td>"
        f"<td>{_html_text(evaluation.total_decisions)}</td>"
        f"<td>{_html_text(f'{evaluation.fallback_frequency:.4%}' if evaluation.fallback_frequency is not None else 'N/A')}</td>"
        "</tr>"
        for evaluation in result.evaluations
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Fallback diagnostics</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-fallback-table'>"
        + "<thead><tr><th>Policy</th><th>Fallback decisions</th><th>Total decisions</th><th>Fallback frequency</th></tr></thead>"
        + f"<tbody>{rows}</tbody></table></div>"
        + "</section>"
    )


def render_planning_diagnostics(comparison: object) -> str:
    """Render only compact VI/PI comparison diagnostics for N10."""

    diagnostics = (
        ("Max value difference", f"{comparison.max_value_difference:.6e}"),
        ("Policy differences", comparison.policy_difference_count),
        ("Agreed within tolerance", comparison.agreed_within_tolerance),
        ("Faster algorithm", comparison.faster_algorithm),
    )
    diagnostic_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in diagnostics
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Comparison diagnostics</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-compact-table'>"
        + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
        + f"<tbody>{diagnostic_rows}</tbody></table></div>"
        + "</section>"
    )


def render_baseline_result(result: BaselineResult) -> str:
    """Render baseline summaries and run metadata as notebook HTML."""

    summary_rows = []
    for env_id, summary in result.summaries.items():
        episodes = [episode for episode in result.episodes if episode.env_id == env_id]
        terminated_count = sum(episode.terminated for episode in episodes)
        truncated_count = sum(episode.truncated for episode in episodes)
        summary_rows.append(
            f"<tr><td>{_html_text(env_id)}</td><td>{summary.episode_count}</td>"
            f"<td>{summary.mean_return:.2f}</td><td>{summary.std_return:.2f}</td>"
            f"<td>{summary.median_return:.2f}</td><td>{summary.min_return:.2f}</td>"
            f"<td>{summary.max_return:.2f}</td><td>{summary.mean_length:.2f}</td>"
            f"<td>{terminated_count}</td><td>{truncated_count}</td></tr>"
        )

    configuration = result.run_metadata.configuration
    baseline_config = configuration.get("baseline", {})
    metadata_rows = [
        ("Run ID", result.run_metadata.run_id),
        ("Python", result.run_metadata.python_version),
        ("Gymnasium", result.run_metadata.library_versions.get("gymnasium")),
        ("NumPy", result.run_metadata.library_versions.get("numpy")),
        ("Matplotlib", result.run_metadata.library_versions.get("matplotlib")),
        ("Master seed", configuration["environment"]["master_seed"]),
        ("Episodes/environment", baseline_config["episodes_per_environment"]),
        ("Rolling window", baseline_config["rolling_window"]),
        ("Policy", baseline_config["policy_id"]),
        ("Status", result.run_metadata.execution_status),
    ]
    metadata_html = "".join(
        f"<tr><td>{_html_text(key)}</td><td>{_html_text(value)}</td></tr>"
        for key, value in metadata_rows
    )

    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Random Agent baseline</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-baseline-table'>"
        + "<thead><tr><th>Môi trường</th><th>Episodes</th><th>Mean return</th>"
        + "<th>Sample SD</th><th>Median</th><th>Min</th><th>Max</th>"
        + "<th>Mean length</th><th>Terminated</th><th>Truncated</th></tr></thead>"
        + "<tbody>"
        + "".join(summary_rows)
        + "</tbody></table></div>"
        + "<h3 class='lab1-title'>Run metadata</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-metadata-table'>"
        + "<thead><tr><th>Thuộc tính</th><th>Giá trị</th></tr></thead>"
        + "<tbody>"
        + metadata_html
        + "</tbody></table></div>"
        + "</section>"
    )
