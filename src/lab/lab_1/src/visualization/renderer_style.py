"""Shared styling, CSS and small formatting helpers for notebook renderers."""

from __future__ import annotations

from html import escape

import numpy as np
from matplotlib.figure import Figure

from ..contracts import EnvironmentInfo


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
