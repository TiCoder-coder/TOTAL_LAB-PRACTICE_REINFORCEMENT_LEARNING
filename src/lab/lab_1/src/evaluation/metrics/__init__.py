"""Evaluation metrics: episode statistics, planning comparison, policy table.

Split from a single module so each family of metrics can be read on its own.
Public names are unchanged through this package's re-exports.
"""

from .comparison_metrics import (
    assemble_comparison,
    build_comparison_table,
    comparison_summary,
    summarize_evaluation,
)
from .episode_metrics import rolling_mean, summarize_episodes
from .formatting import format_metric
from .planning_metrics import compare_planning_results

__all__ = [
    "assemble_comparison",
    "build_comparison_table",
    "compare_planning_results",
    "comparison_summary",
    "format_metric",
    "rolling_mean",
    "summarize_episodes",
    "summarize_evaluation",
]
