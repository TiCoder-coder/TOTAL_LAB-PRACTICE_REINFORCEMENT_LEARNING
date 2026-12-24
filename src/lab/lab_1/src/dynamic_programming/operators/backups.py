"""Bellman backup operators and greedy policy extraction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ...contracts import EmpiricalMDP
from .expectations import edge_rows, successor_expectations
from .q_values import action_values


def optimality_backup(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
    """Áp dụng toán tử Bellman tối ưu (T V)(s) = max_a Q(s,a).

    Args:
        model: EmpiricalMDP — known_action_mask dùng để xác định state hỗ trợ.
        values: NDArray[np.float64] — shape (N+1,), V(N) = 0.
        gamma: float — hệ số chiết khấu.

    Workflow:
        1. Tính q_values = action_values(model, values, gamma).
        2. Xác định supported = có ít nhất một action hợp lệ tại state
           (np.any(known_action_mask, axis=1)).
        3. Khởi tạo backup = zeros(N+1): terminal_index và mọi ordinary state
           không có action hỗ trợ giữ fixed zero boundary V = 0.
        4. Với các state supported, gán max Q theo trục action (unknown action
           có Q = -inf nên không thắng); trả backup.

    Returns:
        NDArray[np.float64] — vector giá trị mới shape (num_states + 1,)
            sau một Bellman optimality sweep.
    """
    q_values = action_values(model, values, gamma)
    supported = np.any(model.known_action_mask, axis=1)
    backup = np.zeros(model.num_states + 1, dtype=np.float64)
    backup[: model.num_states][supported] = q_values[supported].max(axis=1)
    return backup


def policy_backup(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    policy: NDArray[np.int64],
    gamma: float,
) -> NDArray[np.float64]:
    """Áp dụng toán tử đánh giá policy (T_pi V)(s) = Q(s, pi(s)).

    Args:
        model: EmpiricalMDP — expected_rewards và CSR arrays.
        values: NDArray[np.float64] — shape (N+1,), V(N) = 0.
        policy: NDArray[np.int64] — shape (N+1,), -1 tại unsupported/terminal.
        gamma: float — hệ số chiết khấu.

    Workflow:
        1. Tính expectations = successor_expectations(model, values, edge_rows(model)).
        2. Chọn các ordinary state có policy[s] >= 0, lấy action tương ứng.
        3. Khởi tạo backup = zeros(N+1) để terminal và state có policy = -1 giữ 0;
           gán R_hat[states, actions] + gamma * expectations[states, actions]
           vào đúng các state đó.
        4. Trả backup làm giá trị mới của một sweep đánh giá policy.

    Returns:
        NDArray[np.float64] — vector V_pi mới shape (num_states + 1,).
    """
    expectations = successor_expectations(model, values, edge_rows(model))
    backup = np.zeros(model.num_states + 1, dtype=np.float64)
    ordinary_policy = policy[: model.num_states]
    supported = ordinary_policy >= 0
    states = np.flatnonzero(supported)
    actions = ordinary_policy[supported]
    backup[states] = model.expected_rewards[states, actions] + gamma * expectations[states, actions]
    return backup


def greedy_policy_from_values(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.int64]:
    """Trích policy tham lam argmax_a Q(s,a), dùng sentinel -1 khi không có action.

    Args:
        model: EmpiricalMDP — known_action_mask, CSR arrays.
        values: NDArray[np.float64] — shape (N+1,).
        gamma: float — hệ số chiết khấu.

    Workflow:
        1. Tính q_values = action_values(model, values, gamma), trong đó cặp
           chưa thăm là -inf.
        2. Khởi tạo policy toàn -1 shape (N+1,) để terminal_index và state
           không hỗ trợ mang sentinel -1 (không bao giờ truyền vào env.step).
        3. Với state có ít nhất một Q hữu hạn, dùng np.argmax trên trục action;
           np.argmax tự chọn chỉ số nhỏ nhất khi các Q bằng nhau (tie-break
           lowest_valid_action_index).
        4. Trả policy đã gán cho ordinary state, phần tử terminal giữ -1.

    Returns:
        NDArray[np.int64] — policy shape (num_states + 1,), giá trị là action
            hợp lệ hoặc -1 cho unsupported/terminal.
    """
    q_values = action_values(model, values, gamma)
    policy = np.full(model.num_states + 1, -1, dtype=np.int64)
    supported = np.any(np.isfinite(q_values), axis=1)
    policy[: model.num_states][supported] = np.argmax(q_values[supported], axis=1)
    return policy


def optimality_residual(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> float:
    """Đo sa số tối ưu Bellman ||T V - V||_infinity.

    Args:
        model: EmpiricalMDP — model đã validate.
        values: NDArray[np.float64] — shape (N+1,).
        gamma: float — hệ số chiết khấu.

    Workflow:
        1. Tính backup = optimality_backup(model, values, gamma) từ values hiện tại.
        2. Lấy max(|backup - values|) trên toàn bộ N+1 phần tử, bao gồm cả
           terminal và fixed zero boundary.
        3. Giá trị bằng 0 đúng khi V là điểm bất động của T*, dùng để xác nhận
           hội tụ độc lập với stop_reason của Value Iteration và Policy Iteration.

    Returns:
        float — residual không âm; dùng để so sánh Value Iteration và
            Policy Iteration trên cùng tiêu chuẩn.
    """
    return float(np.max(np.abs(optimality_backup(model, values, gamma) - values)))
