"""Held-out prediction assessment for an estimated empirical MDP."""

from __future__ import annotations

import numpy as np

from ...contracts import EmpiricalMDP, ModelPredictionReport, SamplingResult


def assess_model_predictions(
    model: EmpiricalMDP,
    heldout_samples: SamplingResult,
) -> ModelPredictionReport:
    """Đánh giá khả năng dự đoán của model trên transition held-out (seed stream riêng).

    Args:
        model: EmpiricalMDP — model đã ước lượng từ mẫu sampling.
        heldout_samples: SamplingResult — mẫu độc lập lấy từ stream `validation`,
            không được dùng để fit P_hat / R_hat.

    Workflow:
        1. Kiểm tra heldout_samples.spec_fingerprint == model.spec_fingerprint
           và heldout không rỗng; sai thì raise ValueError.
        2. Duyệt từng TransitionRecord held-out:
           - Nếu (s,a) ngoài bounds hoặc known_action_mask[s,a] = False thì ghi
             vào unsupported_observations và bỏ qua, không tính vào covered_pairs.
           - Nếu cặp được hỗ trợ, tăng covered_pairs, lấy slice CSR của
             row = s * A + a và tìm next_state_index thật trong successor_indices:
               + Có mặt → tăng successor_hits và ghi xác suất model gán cho nó;
               + Vắng mặt → ghi xác suất 0 và thêm vào unsupported_observations.
           - Tính sai số phần thưởng |R_hat(s,a) - reward_quan_sát| và đưa vào
             danh sách reward_errors.
        3. Chia covered_pairs / tổng held-out, successor_hits / covered_pairs,
           lấy trung bình assigned_probabilities và reward_errors; trả về báo cáo
           kèm danh sách các quan sát không được hỗ trợ (không bỏ qua để làm đẹp số).

    Returns:
        ModelPredictionReport — heldout_transitions: int, covered_pairs: int,
            covered_pair_rate: float, successor_support_hits: int,
            successor_support_rate: float, mean_assigned_probability: float,
            mean_reward_absolute_error: float,
            unsupported_observations: tuple[str, ...].
    """
    if heldout_samples.spec_fingerprint != model.spec_fingerprint:
        raise ValueError("heldout_samples spec_fingerprint does not match model spec_fingerprint")
    records = heldout_samples.transitions
    if not records:
        raise ValueError("heldout_samples must contain at least one transition")

    num_actions = model.num_actions
    covered_pairs = 0
    successor_hits = 0
    assigned_probabilities: list[float] = []
    reward_errors: list[float] = []
    unsupported: list[str] = []

    for record in records:
        if record.state_index >= model.num_states or record.action_index >= num_actions:
            unsupported.append(f"pair({record.state_index},{record.action_index}):out_of_range")
            continue
        if not model.known_action_mask[record.state_index, record.action_index]:
            unsupported.append(f"pair({record.state_index},{record.action_index}):unknown")
            continue

        covered_pairs += 1
        row = record.state_index * num_actions + record.action_index
        start = int(model.row_offsets[row])
        stop = int(model.row_offsets[row + 1])
        successors = model.successor_indices[start:stop]
        positions = np.flatnonzero(successors == record.next_state_index)
        if positions.size:
            successor_hits += 1
            assigned_probabilities.append(float(model.probabilities[start + positions[0]]))
        else:
            assigned_probabilities.append(0.0)
            unsupported.append(
                f"pair({record.state_index},{record.action_index}):successor({record.next_state_index})"
            )
        reward_errors.append(
            abs(float(model.expected_rewards[record.state_index, record.action_index]) - record.reward)
        )

    total = len(records)
    return ModelPredictionReport(
        heldout_transitions=total,
        covered_pairs=covered_pairs,
        covered_pair_rate=covered_pairs / total,
        successor_support_hits=successor_hits,
        successor_support_rate=(successor_hits / covered_pairs) if covered_pairs else 0.0,
        mean_assigned_probability=(
            float(np.mean(assigned_probabilities)) if assigned_probabilities else 0.0
        ),
        mean_reward_absolute_error=float(np.mean(reward_errors)) if reward_errors else 0.0,
        unsupported_observations=tuple(unsupported),
    )
