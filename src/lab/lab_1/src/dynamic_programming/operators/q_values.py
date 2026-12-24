"""Action-value computation ``Q(s, a) = R(s, a) + gamma * E[V(s')]``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ...contracts import EmpiricalMDP
from .expectations import edge_rows, successor_expectations


def action_value(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    state: int,
    action: int,
    gamma: float,
) -> float:
    """Tính Q(s,a) = R_hat(s,a) + gamma * sum_s' P_hat(s'|s,a) V(s') cho một cặp.

    Args:
        model: EmpiricalMDP — expected_rewards, known_action_mask, row_offsets,
            successor_indices, probabilities.
        values: NDArray[np.float64] — vector giá trị shape (N+1,).
        state: int — chỉ số ordinary state ∈ [0, N).
        action: int — chỉ số action ∈ [0, A).
        gamma: float — hệ số chiết khấu.

    Workflow:
        1. Kiểm tra state và action nằm trong bounds và model.known_action_mask
           tại cặp đó là True; nếu vi phạm thì raise ValueError (không trả 0
           hay -inf giả cho cặp chưa từng quan sát).
        2. Tính row = state * A + action, lấy slice CSR
           [row_offsets[row] : row_offsets[row+1]] của successor_indices và
           probabilities.
        3. Tính continuation = np.dot(probabilities, values[successors]).
        4. Cộng expected_rewards[state, action] + gamma * continuation → float.

    Returns:
        float — giá trị hành động Q(state, action) trên empirical model.
    """
    if state < 0 or state >= model.num_states:
        raise ValueError(f"state index {state} is outside [0, {model.num_states})")
    if action < 0 or action >= model.num_actions:
        raise ValueError(f"action index {action} is outside [0, {model.num_actions})")
    if not model.known_action_mask[state, action]:
        raise ValueError(f"action {action} is unknown at state {state}")
    row = state * model.num_actions + action
    start, stop = int(model.row_offsets[row]), int(model.row_offsets[row + 1])
    successors = model.successor_indices[start:stop]
    probabilities = model.probabilities[start:stop]
    continuation = float(np.dot(probabilities, values[successors]))
    return float(model.expected_rewards[state, action]) + gamma * continuation


def action_values(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    gamma: float,
) -> NDArray[np.float64]:
    """Tính toàn bộ bảng Q(s,a) vector hóa, đánh dấu cặp chưa thăm là -inf.

    Args:
        model: EmpiricalMDP — expected_rewards, known_action_mask, CSR arrays.
        values: NDArray[np.float64] — shape (N+1,).
        gamma: float — hệ số chiết khấu.

    Workflow:
        1. Gọi successor_expectations(model, values, edge_rows(model)) một lần
           để có kỳ vọng successor cho mọi row, tránh lặp Python.
        2. Khởi tạo q_values toàn -np.inf shape (N, A) để unknown action bị
           loại khỏi phép max sau này.
        3. Chỉ tại known_action_mask gán R_hat + gamma * expectations, bảo đảm
           Value Iteration và Policy Iteration dùng chung đúng một định nghĩa Q(s,a).

    Returns:
        NDArray[np.float64] — bảng Q shape (num_states, num_actions),
            -inf ở mọi cặp (s,a) chưa có sample.
    """
    expectations = successor_expectations(model, values, edge_rows(model))
    q_values = np.full((model.num_states, model.num_actions), -np.inf, dtype=np.float64)
    q_values[model.known_action_mask] = (
        model.expected_rewards[model.known_action_mask]
        + gamma * expectations[model.known_action_mask]
    )
    return q_values
