"""Renderers for MDP specification, discretization and sampling outputs."""

from __future__ import annotations

from html import escape
from typing import Iterable

import numpy as np

from ..contracts import EnvironmentInfo
from .renderer_style import (
    _NOTEBOOK_CSS,
    _format_actions,
    _format_box,
    _format_vector,
    _html_text,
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
