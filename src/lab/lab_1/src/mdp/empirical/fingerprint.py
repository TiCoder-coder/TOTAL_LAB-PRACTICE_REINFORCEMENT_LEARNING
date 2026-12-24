"""Model fingerprinting for the empirical MDP."""

from __future__ import annotations

import hashlib

import numpy as np


def model_fingerprint(
    num_states: int,
    num_actions: int,
    terminal_index: int,
    successor_indices: np.ndarray,
    probabilities: np.ndarray,
    transition_counts: np.ndarray,
    visit_counts: np.ndarray,
    expected_rewards: np.ndarray,
    spec_fingerprint: str,
) -> str:
    """Băm nội dung empirical model thành một định danh tất định để so sánh artifact.

    Args:
        num_states: int — số ordinary state N.
        num_actions: int — số action A.
        terminal_index: int — chỉ số sentinel N.
        successor_indices: NDArray[np.int64] — successor của từng cạnh CSR.
        probabilities: NDArray[np.float64] — P_hat của từng cạnh.
        transition_counts: NDArray[np.int64] — N(s,a,s') của từng cạnh.
        visit_counts: NDArray[np.int64] — N(s,a) dạng (N, A).
        expected_rewards: NDArray[np.float64] — R_hat dạng (N, A), có NaN.
        spec_fingerprint: str — fingerprint của discretization spec.

    Workflow:
        1. Khởi tạo hashlib.sha256 và cập nhật bộ ba kích thước dạng int64.
        2. Lần lượt cập nhật các mảng theo thứ tự cố định, ép contiguous để
           cùng một nội dung luôn cho cùng byte stream; riêng NaN trong
           expected_rewards được chuẩn hóa về -1e9 để hai model giống hệt
           nhau không bị khác hash chỉ vì biểu diễn NaN.
        3. Thêm spec_fingerprint vào cuối digest để model gắn chặt với grid
           đã encode, rồi trả chuỗi hex.

    Returns:
        str — hex SHA-256 của model; mọi DPResult/PlanningComparison sau đó
            đều mang fingerprint này để chứng minh cùng một model nguồn.
    """
    digest = hashlib.sha256()
    digest.update(np.asarray([num_states, num_actions, terminal_index], dtype=np.int64).tobytes())
    for array in (
        successor_indices,
        probabilities,
        transition_counts,
        visit_counts,
        np.nan_to_num(expected_rewards, nan=-1e9),
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(spec_fingerprint.encode("utf-8"))
    return digest.hexdigest()
