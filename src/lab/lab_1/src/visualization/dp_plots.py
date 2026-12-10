import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from ..contracts import PlanningComparison


def plot_planning_convergence(comparison: PlanningComparison) -> Figure:
    vi = comparison.vi_result
    pi = comparison.pi_result
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    if vi.residual_history.size:
        axes[0].semilogy(
            np.arange(1, vi.residual_history.size + 1),
            vi.residual_history,
            color="#2563eb",
            label="Value Iteration",
        )
    if pi.residual_history.size:
        axes[0].semilogy(
            np.arange(1, pi.residual_history.size + 1),
            pi.residual_history,
            color="#dc2626",
            marker="o",
            label="Policy Iteration",
        )
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Bellman residual (log)")
    axes[0].set_title("Convergence Residuals")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    labels = ["Backups", "Edge evaluations"]
    vi_values = [vi.backup_count, vi.edge_evaluation_count]
    pi_values = [pi.backup_count, pi.edge_evaluation_count]
    positions = np.arange(len(labels))
    width = 0.35
    axes[1].bar(positions - width / 2, vi_values, width, label="VI", color="#2563eb")
    axes[1].bar(positions + width / 2, pi_values, width, label="PI", color="#dc2626")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Computation Cost")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    rows = list(comparison.metrics_table)
    axes[2].axis("off")
    table = axes[2].table(
        cellText=[[name, left, right] for name, left, right in rows],
        colLabels=["Metric", "VI", "PI"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.35)
    axes[2].set_title("Planning Comparison")

    fig.tight_layout()
    return fig
