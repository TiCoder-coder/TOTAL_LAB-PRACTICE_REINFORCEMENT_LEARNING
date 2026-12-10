from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from ..contracts import ComparisonResult
from ..evaluation.metrics import rolling_mean

_POLICY_COLORS = {
    "random": "#6b7280",
    "value_iteration": "#2563eb",
    "policy_iteration": "#dc2626",
}


def _color_for(policy_id: str, index: int) -> str:
    if policy_id in _POLICY_COLORS:
        return _POLICY_COLORS[policy_id]
    palette = ("#6b7280", "#2563eb", "#dc2626", "#059669")
    return palette[index % len(palette)]


def _label(evaluation) -> str:
    return evaluation.policy_id.replace("_", " ").title()


def plot_mean_return_comparison(result: ComparisonResult) -> Figure:
    evaluations = result.evaluations
    labels = [_label(evaluation) for evaluation in evaluations]
    means = np.asarray([evaluation.summary.mean_return for evaluation in evaluations])
    standard_deviations = np.asarray([evaluation.summary.std_return for evaluation in evaluations])
    colors = [_color_for(evaluation.policy_id, index) for index, evaluation in enumerate(evaluations)]
    positions = np.arange(len(evaluations))

    figure = Figure(figsize=(9, 4.8))
    axis = figure.subplots()
    axis.bar(
        positions,
        means,
        yerr=standard_deviations,
        capsize=6,
        color=colors,
        alpha=0.85,
        edgecolor="black",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Mean undiscounted episode return")
    axis.set_title(
        f"Mean episode return by policy ({result.environment_id}); error bars = sample SD"
    )
    axis.grid(axis="y", alpha=0.25)
    for position, mean, sd in zip(positions, means, standard_deviations):
        axis.annotate(
            f"{mean:.2f} ± {sd:.2f}",
            (position, mean),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    figure.tight_layout()
    return figure


def plot_return_distribution(result: ComparisonResult) -> Figure:
    evaluations = result.evaluations
    data = [
        np.asarray([episode.episode_return for episode in evaluation.episodes], dtype=np.float64)
        for evaluation in evaluations
    ]
    labels = [_label(evaluation) for evaluation in evaluations]

    figure = Figure(figsize=(9, 4.8))
    axis = figure.subplots()
    box = axis.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)
    for patch, evaluation, index in zip(box["boxes"], evaluations, range(len(evaluations))):
        patch.set_facecolor(_color_for(evaluation.policy_id, index))
        patch.set_alpha(0.6)
    axis.set_ylabel("Undiscounted episode return")
    axis.set_title(f"Episode return distribution by policy ({result.environment_id})")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def plot_return_traces(result: ComparisonResult) -> Figure:
    evaluations = result.evaluations
    figure = Figure(figsize=(9, 4.8))
    axis = figure.subplots()
    for index, evaluation in enumerate(evaluations):
        returns = np.asarray(
            [episode.episode_return for episode in evaluation.episodes], dtype=np.float64
        )
        episodes = np.arange(1, returns.size + 1)
        color = _color_for(evaluation.policy_id, index)
        axis.plot(episodes, returns, color=color, alpha=0.25, linewidth=1.0)
        axis.plot(
            episodes,
            rolling_mean(returns, min(10, returns.size)),
            color=color,
            linewidth=2.0,
            label=f"{_label(evaluation)} (rolling mean)",
        )
    axis.set_xlabel("Evaluation episode")
    axis.set_ylabel("Undiscounted episode return")
    axis.set_title(
        f"Fixed-policy performance traces ({result.environment_id}); not training curves"
    )
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def plot_policy_comparison(result: ComparisonResult) -> tuple[Figure, Figure, Figure]:
    return (
        plot_mean_return_comparison(result),
        plot_return_distribution(result),
        plot_return_traces(result),
    )
