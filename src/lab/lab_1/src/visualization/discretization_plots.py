import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from ..mdp.discretization import DiscretizationReport


def plot_discretization(report: DiscretizationReport) -> Figure:
    spec = report.spec
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    pos_edges = spec.edges[0]
    ang_edges = spec.edges[2]
    for x in pos_edges:
        axes[0].axvline(x, color="#94a3b8", linewidth=0.8)
    for y in ang_edges:
        axes[0].axhline(y, color="#94a3b8", linewidth=0.8)
    axes[0].set_xlim(float(pos_edges[0]), float(pos_edges[-1]))
    axes[0].set_ylim(float(ang_edges[0]), float(ang_edges[-1]))
    axes[0].set_xlabel(f"{spec.dimension_names[0]} ({spec.units[0]})")
    axes[0].set_ylabel(f"{spec.dimension_names[2]} ({spec.units[2]})")
    axes[0].set_title("2D Projection: Position vs Angle Grid")

    y_pos = np.arange(4)
    for i in range(4):
        edges = spec.edges[i]
        axes[1].plot(edges, np.full_like(edges, i), "o-", markersize=4)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"{n} ({b} bins)" for n, b in zip(spec.dimension_names, spec.bins)])
    axes[1].set_xlabel("Clipped Value Range")
    axes[1].set_title("Bin Edges per Dimension")
    axes[1].grid(True, axis="x", alpha=0.3)

    bins_choices = [item[0] for item in report.cardinality_comparison]
    state_counts = [item[1] for item in report.cardinality_comparison]
    axes[2].bar([str(b) for b in bins_choices], state_counts, color="#2563eb")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Bins per Dimension")
    axes[2].set_ylabel("Ordinary States (log)")
    axes[2].set_title("State Space Growth (N = k^4)")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    return fig
