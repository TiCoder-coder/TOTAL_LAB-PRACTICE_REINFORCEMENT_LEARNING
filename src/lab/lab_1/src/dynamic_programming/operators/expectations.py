"""Successor-state expectations over the sparse empirical transition model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ...contracts import EmpiricalMDP


def edge_rows(model: EmpiricalMDP) -> NDArray[np.int64]:
    """Gán nhãn row (s, a) cho từng cạnh trong mảng CSR của empirical MDP.

    Args:
        model: EmpiricalMDP — row_offsets, num_states, num_actions.

    Workflow:
        1. Tạo mảng chỉ số row 0..N*A-1 rồi lặp lại mỗi chỉ số đúng bằng số
           cạnh của row đó, lấy từ np.diff(row_offsets).
        2. Kết quả có độ dài bằng successor_indices.size và khớp 1-1 với
           probabilities / transition_counts, để các phép tính kỳ vọng có thể
           dùng np.bincount thay vì vòng lặp Python.

    Returns:
        NDArray[np.int64] — row id của từng cạnh, dùng làm đối số `rows` cho
            successor_expectations.
    """
    return np.repeat(
        np.arange(model.num_states * model.num_actions, dtype=np.int64),
        np.diff(model.row_offsets),
    )


def successor_expectations(
    model: EmpiricalMDP,
    values: NDArray[np.float64],
    rows: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Tính kỳ vọng successor E[V(s')] = sum_s' P(s'|s,a) V(s') cho mọi cặp (s,a).

    Args:
        model: EmpiricalMDP — probabilities và successor_indices dạng CSR.
        values: NDArray[np.float64] — vector giá trị shape (N+1,), phần tử cuối
            là V(N) = 0 của terminal sentinel.
        rows: NDArray[np.int64] — nhãn row của từng cạnh, từ edge_rows(model).

    Workflow:
        1. Nhân từng phần tử probabilities với values[successor_indices] để được
           đóng góp có trọng số của từng cạnh; transition tới terminal tự động
           đóng góp P * V(N) = 0, không bootstrap sau termination.
        2. Dùng np.bincount(rows, weights=contributions, minlength=N*A) cộng dồn
           đóng góp về đúng row (s, a), kể cả row không có cạnh nhận giá trị 0.
        3. Reshape mảng kết quả về (num_states, num_actions).

    Returns:
        NDArray[np.float64] — kỳ vọng successor shape (num_states, num_actions),
            là thành phần dùng chung cho Q(s,a) của cả Value Iteration và
            Policy Iteration.
    """
    contributions = model.probabilities * values[model.successor_indices]
    sums = np.bincount(
        rows,
        weights=contributions,
        minlength=model.num_states * model.num_actions,
    )
    return sums.reshape(model.num_states, model.num_actions)
