"""Policy evaluation by iterative application of the Bellman policy backup."""

from __future__ import annotations

import time

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ..contracts import EmpiricalMDP
from .operators import policy_backup


def evaluate_policy(
    model: EmpiricalMDP,
    policy: np.ndarray,
    config: DPConfig,
    deadline: float,
) -> tuple[np.ndarray, int, bool, str]:
    """Đánh giá lặp một policy cố định bằng V <- T_pi V có giới hạn sweep và deadline.

    Args:
        model: EmpiricalMDP — model đã validate.
        policy: NDArray[np.int64] — shape (N+1,), action hoặc -1.
        config: DPConfig — pi_evaluation_tolerance, pi_max_inner_sweeps, gamma.
        deadline: float — mốc perf_counter tuyệt đối do policy_iteration tính từ
            planning_wall_time_cap_seconds.

    Workflow:
        1. Khởi tạo values = zeros(N+1) và sweeps = 0.
        2. Lặp tối đa pi_max_inner_sweeps: gọi policy_backup để có backup mới,
           tăng sweeps, tính delta = max|backup - values| rồi cập nhật values.
        3. Nếu delta <= pi_evaluation_tolerance thì dừng thành công với reason
           "EVALUATION_CONVERGED"; nếu time.perf_counter() vượt deadline thì
           dừng với "WALL_TIME_CAP" và converged = False.
        4. Nếu chạy hết số sweep mà chưa đạt hai điều kiện trên thì trả
           "EVALUATION_BUDGET_EXHAUSTED" và converged = False, không tự động
           coi Policy Iteration đã hội tụ.

    Returns:
        tuple[np.ndarray, int, bool, str] — (values: NDArray[np.float64] shape
            (N+1,), sweeps: int, converged: bool, stop_reason: str).
    """
    values = np.zeros(model.num_states + 1, dtype=np.float64)
    sweeps = 0
    for _ in range(config.pi_max_inner_sweeps):
        backup = policy_backup(model, values, policy, config.gamma)
        sweeps += 1
        delta = float(np.max(np.abs(backup - values)))
        values = backup
        if delta <= config.pi_evaluation_tolerance:
            return values, sweeps, True, "EVALUATION_CONVERGED"
        if time.perf_counter() > deadline:
            return values, sweeps, False, "WALL_TIME_CAP"
    return values, sweeps, False, "EVALUATION_BUDGET_EXHAUSTED"
