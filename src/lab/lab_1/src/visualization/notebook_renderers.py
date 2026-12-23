"""Backward-compatible facade over the notebook renderer modules.

The former 685-line module was split into ``renderer_style`` (CSS and shared
formatting), ``renderer_mdp`` (MDP, discretization and sampling tables) and
``renderer_tables`` (planning, evaluation and baseline tables). This module
re-exports every previous public name so notebook imports keep working.
"""

from .renderer_mdp import (
    render_discretization_report,
    render_empirical_mdp_reports,
    render_environment_inspection,
    render_mdp_specification,
    render_sampling_coverage,
)
from .renderer_style import display_figure
from .renderer_tables import (
    render_baseline_result,
    render_evaluation_config,
    render_evaluation_identity,
    render_fallback_diagnostics,
    render_planning_diagnostics,
    render_policy_iteration_result,
    render_value_iteration_result,
)

__all__ = [
    "display_figure",
    "render_baseline_result",
    "render_discretization_report",
    "render_empirical_mdp_reports",
    "render_environment_inspection",
    "render_evaluation_config",
    "render_evaluation_identity",
    "render_fallback_diagnostics",
    "render_mdp_specification",
    "render_planning_diagnostics",
    "render_policy_iteration_result",
    "render_sampling_coverage",
    "render_value_iteration_result",
]
