"""Backward-compatible facade over step trace, rendering and learning plots.

The former 721-line module was split into ``step_trace`` (recording),
``step_rendering`` (frames, keyframes, GIF) and ``step_plots`` /
``learning_plots`` (figures). This module re-exports every previous public
name so existing imports, including the notebook, keep working.
"""

from .learning_plots import (
    plot_discretization_tradeoff,
    plot_dp_value_and_policy_map,
    plot_fallback_locations,
    plot_model_prediction_accuracy,
    plot_resource_comparison,
    plot_return_histogram,
    plot_sampling_coverage_and_heatmap,
)
from .step_plots import (
    plot_cartpole_step_trajectory,
    plot_mountaincar_phase_portrait,
    plot_mountaincar_step_trajectory,
)
from .step_rendering import (
    plot_step_keyframes,
    render_state_frame,
    save_episode_gif,
)
from .step_trace import StepTrace, capture_episode_trace

__all__ = [
    "StepTrace",
    "capture_episode_trace",
    "plot_cartpole_step_trajectory",
    "plot_discretization_tradeoff",
    "plot_dp_value_and_policy_map",
    "plot_fallback_locations",
    "plot_model_prediction_accuracy",
    "plot_mountaincar_phase_portrait",
    "plot_mountaincar_step_trajectory",
    "plot_resource_comparison",
    "plot_return_histogram",
    "plot_sampling_coverage_and_heatmap",
    "plot_step_keyframes",
    "render_state_frame",
    "save_episode_gif",
]
