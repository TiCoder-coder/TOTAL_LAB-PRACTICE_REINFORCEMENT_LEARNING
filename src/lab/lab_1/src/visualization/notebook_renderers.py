"""HTML renderers used by the Lab 1 notebook.

The renderers return HTML strings; display_figure handles figure display and
cleanup. These helpers do not calculate metrics or mutate experiment data.
"""

from __future__ import annotations

from html import escape
from typing import Iterable

import numpy as np
from matplotlib.figure import Figure

from ..contracts import BaselineResult, EnvironmentInfo


_NOTEBOOK_CSS = """
<style>
.lab1-output {
    --nb-text: #0f172a;
    --nb-muted: #475569;
    --nb-surface: #ffffff;
    --nb-surface-alt: #f8fafc;
    --nb-border: #cbd5e1;
    --nb-header: #163f70;
    --nb-shadow: rgba(15, 23, 42, 0.12);
}
@media (prefers-color-scheme: dark) {
    .lab1-output {
        --nb-text: #f1f5f9;
        --nb-muted: #cbd5e1;
        --nb-surface: #1e293b;
        --nb-surface-alt: #273449;
        --nb-border: #475569;
        --nb-header: #28558a;
        --nb-shadow: rgba(0, 0, 0, 0.28);
    }
}
.lab1-output { color: var(--nb-text); }
.lab1-output .lab1-title,
.lab1-output .lab1-subtitle { color: var(--nb-text); }
.lab1-output .lab1-title { margin: 12px 0 8px 0; }
.lab1-output .lab1-subtitle { margin: 18px 0 6px 0; }
.lab1-output .lab1-table-wrap { overflow-x: auto; margin: 8px 0 18px 0; }
.lab1-output .lab1-table {
    width: max-content;
    max-width: none;
    min-width: 760px;
    border-collapse: collapse;
    color: var(--nb-text);
    background: var(--nb-surface);
    border: 1px solid var(--nb-border);
    font-size: 13px;
}
.lab1-output .lab1-summary-table {
    width: 680px;
    min-width: 680px;
    max-width: 680px;
    table-layout: fixed;
}
.lab1-output .lab1-detail-table {
    width: 760px;
    min-width: 760px;
    max-width: 760px;
    table-layout: fixed;
}
.lab1-output .lab1-detail-table th:first-child,
.lab1-output .lab1-detail-table td:first-child {
    width: 180px;
}
.lab1-output .lab1-metadata-table {
    width: 460px;
    min-width: 460px;
    max-width: 460px;
    table-layout: fixed;
}
.lab1-output .lab1-metadata-table th:first-child,
.lab1-output .lab1-metadata-table td:first-child {
    width: 230px;
}
.lab1-output .lab1-baseline-table {
    width: 1100px;
    min-width: 1100px;
    max-width: 1100px;
    table-layout: fixed;
}
.lab1-output .lab1-baseline-table th:first-child,
.lab1-output .lab1-baseline-table td:first-child {
    width: 170px;
}
.lab1-output .lab1-config-table {
    width: 760px;
    min-width: 760px;
    max-width: 760px;
    table-layout: fixed;
}
.lab1-output .lab1-compact-table {
    width: 460px;
    min-width: 460px;
    max-width: 460px;
    table-layout: fixed;
}
.lab1-output .lab1-compact-table th:first-child,
.lab1-output .lab1-compact-table td:first-child {
    width: 230px;
}
.lab1-output .lab1-fallback-table {
    width: 760px;
    min-width: 760px;
    max-width: 760px;
    table-layout: fixed;
}
.lab1-output .lab1-fallback-table th:first-child,
.lab1-output .lab1-fallback-table td:first-child {
    width: 190px;
}
.lab1-output .lab1-table th {
    background: var(--nb-header);
    color: #ffffff;
    padding: 9px;
    text-align: center;
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.5;
}
.lab1-output .lab1-table td {
    padding: 8px 10px;
    color: var(--nb-text);
    background: var(--nb-surface);
    border: 1px solid var(--nb-border);
    vertical-align: top;
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.5;
}
.lab1-output .lab1-summary-table td {
    text-align: center;
    white-space: nowrap;
}
.lab1-output .lab1-summary-table td:first-child {
    text-align: left;
    font-weight: 600;
}
.lab1-output .lab1-table tr:nth-child(even) td {
    background: var(--nb-surface-alt);
}
.lab1-output .lab1-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 14px;
    margin: 8px 0 22px 0;
}
.lab1-output .lab1-card {
    min-height: 82px;
    padding: 15px 18px;
    border: 1px solid var(--nb-border);
    border-radius: 16px;
    background: var(--nb-surface);
    box-shadow: 0 4px 12px var(--nb-shadow);
}
.lab1-output .lab1-card-value {
    color: var(--nb-text);
    font-size: 28px;
    font-weight: 700;
    line-height: 1.1;
}
.lab1-output .lab1-card-label {
    color: var(--nb-muted);
    font-size: 14px;
    margin-top: 5px;
}
.lab1-output .lab1-status-pass { color: #15803d !important; font-weight: 700; }
.lab1-output .lab1-status-fail { color: #b91c1c !important; font-weight: 700; }
</style>
"""


def display_figure(figure: Figure) -> None:
    """Display a figure once and release its pyplot registration afterward."""

    from IPython.display import display
    import matplotlib.pyplot as plt

    try:
        display(figure)
    finally:
        plt.close(figure)


def _html_text(value: object) -> str:
    return escape(str(value))


def _format_vector(values: object) -> str:
    formatted: list[str] = []
    for value in np.asarray(values).ravel():
        if np.isneginf(value):
            formatted.append("-inf")
        elif np.isposinf(value):
            formatted.append("inf")
        else:
            formatted.append(
                np.format_float_positional(
                    value,
                    precision=8,
                    unique=True,
                    trim="-",
                )
            )
    return "[" + ", ".join(formatted) + "]"


def _format_box(info: EnvironmentInfo) -> str:
    low = _format_vector(info.observation_low)
    high = _format_vector(info.observation_high)
    return (
        f"Box(low={low}, high={high}, shape={info.observation_shape}, "
        f"dtype={info.observation_dtype})"
    )


def _format_actions(info: EnvironmentInfo) -> str:
    return "<br>".join(
        f"{index}: {escape(description)}"
        for index, description in enumerate(info.action_descriptions)
    )


def render_environment_inspection(
    environment_infos: Iterable[EnvironmentInfo],
) -> str:
    """Render environment overview and details as notebook-safe HTML."""

    infos = tuple(environment_infos)
    summary_rows = "".join(
        "<tr>"
        f"<td>{_html_text(info.env_id)}</td>"
        f"<td>{_html_text(info.observation_shape)}</td>"
        f"<td>{info.action_count}</td>"
        f"<td>{info.max_episode_steps}</td>"
        "</tr>"
        for info in infos
    )

    detail_sections = []
    for info in infos:
        detail_sections.append(
            "<h4 class='lab1-subtitle'>"
            + _html_text(info.env_id)
            + "</h4>"
            + "<div class='lab1-table-wrap'><table class='lab1-table lab1-detail-table'>"
            + "<thead><tr><th>Trường</th><th>Giá trị</th></tr></thead><tbody>"
            + f"<tr><td>Observation space</td><td>{_html_text(_format_box(info))}</td></tr>"
            + f"<tr><td>Ý nghĩa observation</td><td>{_html_text(', '.join(info.observation_names))}</td></tr>"
            + f"<tr><td>Action space</td><td>{_html_text(f'Discrete({info.action_count})')}</td></tr>"
            + f"<tr><td>Action</td><td>{_format_actions(info)}</td></tr>"
            + f"<tr><td>Reward</td><td>{_html_text(info.reward_rule)}</td></tr>"
            + f"<tr><td>Termination</td><td>{_html_text(info.termination_rule)}</td></tr>"
            + f"<tr><td>Truncation</td><td>{_html_text(info.truncation_rule)}</td></tr>"
            + "</tbody></table></div>"
        )

    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<h3 class='lab1-title'>Tổng quan môi trường</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-summary-table'>"
        + "<thead><tr><th>Môi trường</th><th>Observation shape</th>"
        + "<th>Số action</th><th>Giới hạn bước</th></tr></thead>"
        + "<tbody>"
        + summary_rows
        + "</tbody></table></div>"
        + "".join(detail_sections)
        + "</section>"
    )


def render_mdp_specification(spec: object) -> str:
    """Render the CartPole MDP specification as one presentation table."""

    def format_bound(value: float) -> str:
        if np.isneginf(value):
            return "-inf"
        if np.isposinf(value):
            return "inf"
        return f"{value:.6g}"

    state_details = "<br>".join(
        " — ".join(
            (
                _html_text(f"{component.name} ({component.unit})"),
                _html_text(component.meaning),
                _html_text(
                    f"[{format_bound(component.low)}, {format_bound(component.high)}]"
                ),
            )
        )
        for component in spec.state_components
    )
    action_details = "<br>".join(
        f"{value}: {_html_text(description)}"
        for value, description in zip(
            spec.action_space_values,
            spec.action_descriptions,
        )
    )
    rows = (
        ("S — State", f"Continuous space (|S| = ∞)<br>{state_details}"),
        ("A — Action", action_details),
        ("P — Transition", _html_text(spec.transition_model_note)),
        ("R — Reward", _html_text(spec.reward_rule)),
        ("γ — Discount", _html_text(f"{spec.planning_gamma:g}")),
        (
            "Episode boundary",
            "<b>Termination:</b> "
            + _html_text(spec.termination_rule)
            + "<br><b>Truncation:</b> "
            + _html_text(spec.truncation_rule),
        ),
    )
    table_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{value}</td></tr>"
        for label, value in rows
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + f"<h3 class='lab1-title'>{_html_text(spec.env_id)} as an MDP</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-detail-table'>"
        + "<thead><tr><th>Thành phần</th><th>Mô tả</th></tr></thead>"
        + f"<tbody>{table_rows}</tbody></table></div>"
        + "</section>"
    )


def render_discretization_report(report: object) -> str:
    """Render presentation-level discretization configuration as notebook HTML."""

    spec = report.spec
    dimension_rows = "".join(
        "<tr>"
        f"<td>{_html_text(name)}</td>"
        f"<td>{_html_text(unit)}</td>"
        f"<td>{bins}</td>"
        f"<td>[{edges[0]:.6g}, {edges[-1]:.6g}]</td>"
        f"<td>{width:.6g}</td>"
        "</tr>"
        for name, unit, bins, edges, width in zip(
            spec.dimension_names,
            spec.units,
            spec.bins,
            spec.edges,
            report.bin_widths,
        )
    )
    cards = [
        (spec.num_states, "Ordinary states"),
        (spec.terminal_index, "Terminal ID"),
        (report.total_value_array_size, "Value array size"),
    ]
    cards_html = "".join(
        f"<div class='lab1-card'><div class='lab1-card-value'>{_html_text(value)}</div>"
        f"<div class='lab1-card-label'>{_html_text(label)}</div></div>"
        for value, label in cards
    )
    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<div class='lab1-cards'>"
        + cards_html
        + "</div>"
        + "<h3 class='lab1-title'>Cấu hình discretization</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-config-table'>"
        + "<thead><tr><th>Chiều</th><th>Đơn vị</th><th>Số bins</th>"
        + "<th>Range</th><th>Bin width</th></tr></thead>"
        + "<tbody>"
        + dimension_rows
        + "</tbody></table></div>"
        + "</section>"
    )


def render_sampling_coverage(
    coverage: object,
    total_states: int,
    action_count: int,
    collection_cutoff: bool,
    stop_reason: str | None,
) -> str:
    """Render presentation-level transition sampling results."""

    state_coverage = 100.0 * coverage.unique_ordinary_states / total_states
    state_action_coverage = (
        100.0 * coverage.unique_state_action_pairs / (total_states * action_count)
    )
    cards = [
        (coverage.total_transitions, "Total Transitions"),
        (coverage.unique_ordinary_states, "Observed States"),
        (coverage.unique_state_action_pairs, "State–Action Pairs"),
        (coverage.successor_edges, "Successor Edges"),
    ]
    cards_html = "".join(
        f"<div class='lab1-card'><div class='lab1-card-value'>{_html_text(value)}</div>"
        f"<div class='lab1-card-label'>{_html_text(label)}</div></div>"
        for value, label in cards
    )
    result_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in (
            ("State Coverage", f"{state_coverage:.2f}%"),
            ("State–Action Coverage", f"{state_action_coverage:.2f}%"),
            ("Unsupported States", f"{coverage.unsupported_state_percentage:.2f}%"),
            ("Stop Reason", stop_reason or "—"),
        )
    )

    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + "<div class='lab1-cards'>"
        + cards_html
        + "</div>"
        + "<h3 class='lab1-title'>Transition sampling results</h3>"
        + "<div class='lab1-table-wrap'><table class='lab1-table lab1-compact-table'>"
        + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
        + "<tbody>"
        + result_rows
        + "</tbody></table></div>"
        + "</section>"
    )


def render_empirical_mdp_reports(
    validation: object,
    prediction: object,
) -> str:
    """Render N07 model validation and prediction results as notebook HTML."""

    status = "PASS" if validation.is_valid else "FAIL"
    status_class = " class='lab1-status-pass'" if validation.is_valid else " class='lab1-status-fail'"
    validation_rows = (
        f"<tr><td>Validation status</td><td{status_class}>{_html_text(status)}</td></tr>"
        + "".join(
            f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
            for label, value in (
                ("Known rows", validation.known_row_count),
                ("Unknown rows", validation.unknown_row_count),
                ("Max row-sum error", f"{validation.max_row_sum_error:.6g}"),
                ("Count conservation error", validation.count_conservation_error),
            )
        )
    )
    prediction_rows = "".join(
        f"<tr><td>{_html_text(label)}</td><td>{_html_text(value)}</td></tr>"
        for label, value in (
            ("Validation transitions", prediction.heldout_transitions),
            ("Covered pairs", prediction.covered_pairs),
            ("Successor support hits", prediction.successor_support_hits),
            ("Mean assigned probability", f"{prediction.mean_assigned_probability:.6g}"),
            ("Mean reward absolute error", f"{prediction.mean_reward_absolute_error:.6g}"),
        )
    )

    def result_table(title: str, rows: str) -> str:
        return (
            f"<h3 class='lab1-title'>{_html_text(title)}</h3>"
            + "<div class='lab1-table-wrap'><table class='lab1-table lab1-metadata-table'>"
            + "<thead><tr><th>Chỉ số</th><th>Giá trị</th></tr></thead>"
            + f"<tbody>{rows}</tbody></table></div>"
        )

    return (
        _NOTEBOOK_CSS
        + "<section class='lab1-output'>"
        + result_table("Model validation", validation_rows)
        + result_table("Model prediction on validation samples", prediction_rows)
        + "</section>"
    )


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
