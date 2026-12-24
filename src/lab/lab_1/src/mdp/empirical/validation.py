"""Structural and probabilistic validation of an estimated empirical MDP."""

from __future__ import annotations

import numpy as np

from ...contracts import EmpiricalMDP, ModelValidationReport


def _invalid(row_count: int, issues: list[str]) -> ModelValidationReport:
    return ModelValidationReport(
        is_valid=False,
        known_row_count=0,
        unknown_row_count=row_count,
        max_row_sum_error=0.0,
        count_conservation_error=0,
        issues=tuple(issues),
    )


def validate_empirical_mdp(model: EmpiricalMDP) -> ModelValidationReport:
    """Kiểm chứng cấu trúc CSR, chuẩn hóa xác suất, bảo toàn counts và reward support.

    Args:
        model: EmpiricalMDP — model cần kiểm tra trước khi đưa vào Value Iteration
            và Policy Iteration.

    Workflow:
        1. Từ chối num_states hoặc num_actions không dương; khởi tạo danh sách
           issues để gom mọi vi phạm thay vì dừng ở lỗi đầu tiên.
        2. Kiểm tra terminal_index == num_states, shape row_offsets == (N*A+1,),
           ba mảng edge có cùng shape, row_offsets[0] = 0,
           row_offsets[-1] = số edge, không giảm, successor ∈ [0, N], và shape
           của visit_counts / expected_rewards / known_action_mask == (N, A).
           Nếu vi phạm cấu trúc thì trả báo cáo invalid sớm để không đánh giá
           mảng sai shape.
        3. Kiểm tra known_action_mask khớp chính xác (visit_counts > 0).
        4. Dùng np.add.reduceat theo row_offsets để cộng transition_counts trên
           từng row và so với visit_counts (count conservation), đồng thời kiểm
           tra row_offsets phủ đúng mọi edge một lần.
        5. Kiểm tra probabilities hữu hạn, không âm và mỗi row đã biết có
           |sum(P) - 1| <= 1e-9; lưu max_row_sum_error lớn nhất.
        6. Kiểm tra expected_rewards hữu hạn tại mọi cặp known_action_mask=True
           và không có giá trị hữu hạn nào ở cặp chưa biết.
        7. Đóng gói is_valid = (issues rỗng) cùng các chỉ số lỗi và danh sách
           issues thành ModelValidationReport.

    Returns:
        ModelValidationReport — is_valid: bool, known_row_count: int,
            unknown_row_count: int, max_row_sum_error: float,
            count_conservation_error: int, issues: tuple[str, ...].
    """
    issues: list[str] = []
    if model.num_states <= 0 or model.num_actions <= 0:
        return ModelValidationReport(
            is_valid=False,
            known_row_count=0,
            unknown_row_count=0,
            max_row_sum_error=0.0,
            count_conservation_error=0,
            issues=("num_states and num_actions must be positive",),
        )

    row_count = model.num_states * model.num_actions

    if model.terminal_index != model.num_states:
        issues.append("terminal_index must equal num_states")
    if model.row_offsets.ndim != 1 or model.row_offsets.shape != (row_count + 1,) or model.row_offsets.size == 0:
        issues.append("row_offsets shape mismatch")
        return _invalid(row_count, issues)
    if model.successor_indices.ndim != 1 or model.probabilities.shape != model.successor_indices.shape or model.transition_counts.shape != model.successor_indices.shape:
        issues.append("edge arrays shape mismatch")
        return _invalid(row_count, issues)
    if model.row_offsets[0] != 0 or model.row_offsets[-1] != model.successor_indices.size:
        issues.append("row_offsets boundaries inconsistent with edge arrays")
    if np.any(np.diff(model.row_offsets) < 0):
        issues.append("row_offsets must be nondecreasing")
    if model.successor_indices.size and (
        model.successor_indices.min() < 0 or model.successor_indices.max() > model.terminal_index
    ):
        issues.append("successor index out of range")
    if model.visit_counts.shape != (model.num_states, model.num_actions):
        issues.append("visit_counts shape mismatch")
    if model.expected_rewards.shape != (model.num_states, model.num_actions):
        issues.append("expected_rewards shape mismatch")
    if model.known_action_mask.shape != (model.num_states, model.num_actions):
        issues.append("known_action_mask shape mismatch")

    if issues:
        return _invalid(row_count, issues)

    if not np.array_equal(model.known_action_mask, model.visit_counts > 0):
        issues.append("known_action_mask inconsistent with visit_counts")

    edge_row_counts = np.diff(model.row_offsets)
    non_empty_rows = edge_row_counts > 0
    row_transition_sums = np.zeros(row_count, dtype=np.int64)
    if np.any(non_empty_rows):
        row_transition_sums[non_empty_rows] = np.add.reduceat(
            model.transition_counts, model.row_offsets[:-1][non_empty_rows]
        )
    flat_visits = model.visit_counts.ravel()
    per_row_diff = np.abs(row_transition_sums - flat_visits)
    count_conservation_error = int(np.sum(per_row_diff))
    if np.any(per_row_diff != 0):
        issues.append("per-state-action transition counts must sum to visit counts")
    if int(edge_row_counts.sum()) != int(model.transition_counts.size):
        issues.append("row_offsets must cover every stored edge exactly once")
    if np.any(model.probabilities < 0.0) or not np.all(np.isfinite(model.probabilities)):
        issues.append("probabilities must be finite and nonnegative")

    row_sums = np.add.reduceat(
        model.probabilities, model.row_offsets[:-1][non_empty_rows]
    ) if np.any(non_empty_rows) else np.empty(0)
    max_row_sum_error = float(np.max(np.abs(row_sums - 1.0))) if row_sums.size else 0.0
    if max_row_sum_error > 1e-9:
        issues.append("known rows must sum to one")

    known_row_count = int(np.count_nonzero(non_empty_rows))
    unknown_row_count = int(row_count - known_row_count)
    known_rewards = model.expected_rewards[model.known_action_mask]
    if known_rewards.size and not np.all(np.isfinite(known_rewards)):
        issues.append("expected rewards must be finite for known pairs")
    if np.any(np.isfinite(model.expected_rewards[~model.known_action_mask])):
        issues.append("unknown pairs must not carry a reward estimate")

    return ModelValidationReport(
        is_valid=not issues,
        known_row_count=known_row_count,
        unknown_row_count=unknown_row_count,
        max_row_sum_error=max_row_sum_error,
        count_conservation_error=count_conservation_error,
        issues=tuple(issues),
    )
