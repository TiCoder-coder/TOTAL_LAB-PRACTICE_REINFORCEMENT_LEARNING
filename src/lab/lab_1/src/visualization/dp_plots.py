import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from ..contracts import PlanningComparison


def plot_planning_convergence(comparison: PlanningComparison) -> Figure:
    """Vẽ hai biểu đồ đối chiếu tốc độ hội tụ và chi phí của Value Iteration so với Policy Iteration.

    Args:
        comparison: PlanningComparison — chứa vi_result và pi_result: DPResult.

    Workflow:
        1. Trích vi, pi từ comparison và tạo figure 2 panel ngang.
        2. Panel trái: vẽ residual_history của Value Iteration và Policy Iteration
           trên trục log theo số iteration nếu mảng tương ứng không rỗng; gán
           nhãn trục, tiêu đề, legend và grid để thấy rõ residual cuối tiến về 0.
        3. Panel phải: vẽ bar chart song song [backup_count,
           edge_evaluation_count] của Value Iteration và Policy Iteration để so
           sánh tổng khối lượng tính toán thực tế thay vì chỉ đếm vòng lặp ngoài.
        4. Gọi tight_layout() rồi trả Figure cho notebook N10 hiển thị.

    Returns:
        matplotlib.figure.Figure — gồm residual convergence (log scale) và
            computation cost comparison.
    """
    vi = comparison.vi_result
    pi = comparison.pi_result
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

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

    fig.tight_layout()
    return fig
