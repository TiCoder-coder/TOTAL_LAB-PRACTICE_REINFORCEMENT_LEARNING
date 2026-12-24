"""Policy improvement helpers used by policy iteration."""

from __future__ import annotations

import numpy as np

from ..contracts import EmpiricalMDP
from .operators import action_values


def initial_policy(model: EmpiricalMDP) -> np.ndarray:
    """Khởi tạo policy với action hợp lệ nhỏ nhất cho mỗi state, -1 nếu không có.

    Args:
        model: EmpiricalMDP — known_action_mask shape (N, A).

    Workflow:
        1. Khởi tạo policy toàn -1 shape (N+1,) để terminal_index và state
           unsupported mang sentinel.
        2. Với từng ordinary state, lấy các action có known_action_mask True
           bằng np.flatnonzero; nếu tồn tại thì chọn phần tử đầu tiên (lowest
           valid action index), khớp tie_break của DPConfig.
        3. Trả policy làm điểm xuất phát của vòng cải tiến Policy Iteration.

    Returns:
        np.ndarray — int64 shape (num_states + 1,), chỉ chứa action hợp lệ
            hoặc -1.
    """
    policy = np.full(model.num_states + 1, -1, dtype=np.int64)
    for state in range(model.num_states):
        supported = np.flatnonzero(model.known_action_mask[state])
        if supported.size:
            policy[state] = int(supported[0])
    return policy


def preserve_tied_actions(
    model: EmpiricalMDP,
    values: np.ndarray,
    current_policy: np.ndarray,
    greedy_policy: np.ndarray,
    gamma: float,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Giữ action hiện tại khi nó hòa với Q tốt nhất, tránh Policy Iteration dao động vô hạn.

    Args:
        model: EmpiricalMDP — known_action_mask.
        values: NDArray[np.float64] — shape (N+1,) vừa đánh giá được.
        current_policy: np.ndarray — int64 shape (N+1,), policy trước cải tiến.
        greedy_policy: np.ndarray — int64 shape (N+1,), policy argmax vừa tính.
        gamma: float — hệ số chiết khấu.
        tolerance: float = 1e-12 — độ lệch Q được coi là hai action tương đương.

    Workflow:
        1. Tính q_values = action_values(model, values, gamma) và sao chép
           greedy_policy thành stabilized để không sửa đầu vào.
        2. Với từng state: nếu action hiện tại >= 0 và được hỗ trợ, so
           Q(s, current) với max_a Q(s,a); khi Q(s, current) >= best - tolerance
           thì ghi lại action hiện tại vào stabilized[state].
        3. Nhờ ưu tiên action cũ trong vùng hòa, hai policy tương đương số học
           không bị đổi qua lại mãi làm Policy Iteration báo thay đổi giả.

    Returns:
        np.ndarray — int64 shape (num_states + 1,), policy đã ổn định tie,
            sẵn sàng để đếm số action thực sự thay đổi.
    """
    q_values = action_values(model, values, gamma)
    stabilized = greedy_policy.copy()
    for state in range(model.num_states):
        action = int(current_policy[state])
        if action < 0 or not model.known_action_mask[state, action]:
            continue
        best = float(np.max(q_values[state]))
        if float(q_values[state, action]) >= best - tolerance:
            stabilized[state] = action
    return stabilized


def policy_edge_count(model: EmpiricalMDP, policy: np.ndarray) -> int:
    """Đếm số cạnh CSR thực sự được dùng bởi một policy để quy đổi chi phí tính toán.

    Args:
        model: EmpiricalMDP — row_offsets, num_actions.
        policy: np.ndarray — int64 shape (N+1,).

    Workflow:
        1. Lấy các ordinary state có policy[s] >= 0; nếu không có thì trả 0.
        2. Tính row_indices = states * A + policy[states] cho đúng các row mà
           policy chọn.
        3. Cộng số cạnh của từng row qua row_offsets[row+1] - row_offsets[row]
           để có tổng successor edge evaluation của một sweep policy_backup.

    Returns:
        int — tổng số cạnh thuộc các row (s, pi(s)) hợp lệ.
    """
    valid_states = np.flatnonzero(policy[: model.num_states] >= 0)
    if valid_states.size == 0:
        return 0
    row_indices = valid_states * model.num_actions + policy[valid_states]
    return int(np.sum(model.row_offsets[row_indices + 1] - model.row_offsets[row_indices]))
