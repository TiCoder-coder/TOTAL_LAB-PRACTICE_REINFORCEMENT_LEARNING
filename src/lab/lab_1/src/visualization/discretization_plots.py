import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from ..mdp.discretization import DiscretizationReport


def plot_discretization(report: DiscretizationReport) -> Figure:
    """Vẽ tổng quan 3 biểu đồ của bộ rời rạc hóa trạng thái CartPole-v1.

    Args:
        report: DiscretizationReport — bản tóm tắt lưới rời rạc hóa từ describe_discretization().

    Workflow:
        1. Tạo figure gồm 3 subplot đặt ngang.
        2. Subplot 0: vẽ lưới 2D chiếu lên mặt phẳng cart_position × pole_angle từ các cạnh bin.
        3. Subplot 1: vẽ vị trí các bin edges trên khoảng giá trị đã clip của cả 4 chiều.
        4. Subplot 2: vẽ biểu đồ cột thang log so sánh tăng trưởng số trạng thái N = k^4.
        5. Căn chỉnh bố cục bằng tight_layout() và trả về Figure.

    Returns:
        Figure — đối tượng Matplotlib Figure chứa 3 biểu đồ tổng quan rời rạc hóa.
    """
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


def plot_pole_angle_bins(report: DiscretizationReport) -> Figure:
    """Vẽ chi tiết ranh giới và chỉ số các bin của chiều pole_angle theo cả thang radian và độ.

    Args:
        report: DiscretizationReport — bản tóm tắt lưới chứa spec.edges[2], spec.bins[2]
            và độ rộng bin report.bin_widths[2].

    Workflow:
        1. Trích mảng cạnh bin edges và số bin của chiều pole_angle (chiều thứ 2).
        2. Tô màu xen kẽ từng khoảng bin [low, high], gắn nhãn ID 0..n_bins-1 ở giữa mỗi ô
           và vẽ đường dọc tại từng ranh giới edge.
        3. Thiết lập trục X dưới theo đơn vị radian kèm độ rộng bin, và tạo trục X phụ
           phía trên quy đổi trực tiếp sang đơn vị độ (degrees).
        4. Gắn tiêu đề tổng và căn chỉnh bố cục bằng tight_layout().

    Returns:
        Figure — đối tượng Matplotlib Figure minh họa chi tiết các bin của pole_angle.
    """

    edges = report.spec.edges[2]
    bin_count = report.spec.bins[2]
    fig, axis = plt.subplots(figsize=(10, 3.2))

    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        axis.axvspan(low, high, color="#dbeafe" if index % 2 == 0 else "#eff6ff")
        axis.text(
            (low + high) / 2,
            0.5,
            str(index),
            ha="center",
            va="center",
            color="#163f70",
            fontsize=11,
        )
    for edge in edges:
        axis.axvline(edge, color="#2563eb", linewidth=1.2)

    axis.set_xlim(float(edges[0]), float(edges[-1]))
    axis.set_ylim(0, 1)
    axis.set_yticks([])
    axis.set_xticks(edges)
    axis.set_xticklabels([f"{edge:.3f}" for edge in edges], fontsize=9)
    axis.set_xlabel(
        f"pole_angle (rad) — bin width: {report.bin_widths[2]:.5f} rad "
        f"({np.degrees(report.bin_widths[2]):g}°)"
    )

    degrees_axis = axis.secondary_xaxis("top", functions=(np.degrees, np.radians))
    degrees_axis.set_xticks(np.degrees(edges))
    degrees_axis.set_xticklabels([f"{value:g}°" for value in np.degrees(edges)], fontsize=9)
    degrees_axis.set_xlabel("pole_angle (degrees)")
    fig.suptitle(f"pole_angle — {bin_count} bins / {len(edges)} edges (bin IDs: 0–{bin_count - 1})")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return fig
