"""Formatting helpers for metric tables."""

from __future__ import annotations


def format_metric(value: float | int | None, digits: int = 4) -> str:
    """Format a metric for display, mapping ``None`` to ``NOT_APPLICABLE``."""
    if value is None:
        return "NOT_APPLICABLE"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)
