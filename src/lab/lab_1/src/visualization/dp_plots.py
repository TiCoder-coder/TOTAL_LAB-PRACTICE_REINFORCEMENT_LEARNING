import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from ..contracts import PlanningComparison


def plot_planning_convergence(comparison: PlanningComparison) -> Figure:
    """Vẽ hai biểu đồ tách riêng trục hội tụ của Value Iteration và Policy Iteration.

    Args:
        comparison: PlanningComparison — chứa vi_result và pi_result: DPResult.

    Workflow:
        1. Trích vi, pi từ comparison và tạo figure 2 panel ngang để không gộp nhầm
           đơn vị sweep của VI với outer iteration của PI lên cùng một trục X.
        2. Panel 0: vẽ residual_history của Value Iteration theo số Bellman sweeps (log Y).
        3. Panel 1: vẽ residual_history của Policy Iteration theo số outer iterations (log Y)
           kèm chú thích tổng số inner evaluation sweeps thực tế.
        4. Gọi tight_layout() rồi trả Figure cho notebook N10 và báo cáo HTML.

    Returns:
        matplotlib.figure.Figure — gồm 2 panel hội tụ đúng đơn vị trục X (tránh lặp
            Computation Cost đã có ở biểu đồ Resource Profiling).
    """
    vi = comparison.vi_result
    pi = comparison.pi_result
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    if vi.residual_history.size:
        vi_x = np.arange(1, vi.residual_history.size + 1)
        axes[0].semilogy(vi_x, vi.residual_history, color="#2563eb", linewidth=2.0, label="Value Iteration")
    vi_sweeps = vi.vi_sweeps if vi.vi_sweeps is not None else int(vi.residual_history.size)
    axes[0].set_xlabel("Bellman Sweep")
    axes[0].set_ylabel("Bellman residual (log)")
    axes[0].set_title(f"VI Convergence ({vi_sweeps:,} sweeps · {vi.planning_time_seconds:.3f}s)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    pi_outer = pi.pi_outer_iterations if pi.pi_outer_iterations is not None else int(pi.residual_history.size)
    pi_inner = pi.pi_inner_sweeps if pi.pi_inner_sweeps is not None else 0
    if pi.residual_history.size:
        pi_x = np.arange(1, pi.residual_history.size + 1)
        axes[1].semilogy(
            pi_x,
            pi.residual_history,
            color="#dc2626",
            marker="o",
            linewidth=2.0,
            markersize=6,
            label=f"Policy Iteration ({pi_inner:,} inner sweeps)",
        )
        axes[1].set_xticks(pi_x)
    axes[1].set_xlabel("Outer Policy Iteration")
    axes[1].set_ylabel("Bellman residual (log)")
    axes[1].set_title(f"PI Convergence ({pi_outer} outer iters · {pi.planning_time_seconds:.3f}s)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
