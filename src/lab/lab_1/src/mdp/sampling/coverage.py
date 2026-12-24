"""Coverage diagnostics over the collected transition sample."""

from __future__ import annotations

import numpy as np

from ....config.dynamic_programming_config import DPConfig
from ...contracts import CoverageDiagnostics, TransitionRecord
from ..discretization import StateDiscretizer


def compute_coverage(
    records: tuple[TransitionRecord, ...],
    discretizer: StateDiscretizer,
    num_actions: int,
    config: DPConfig,
) -> CoverageDiagnostics:
    """Đo mức độ bao phủ của mẫu trên không gian state-action rời rạc và báo clipping.

    Args:
        records: tuple[TransitionRecord, ...] — transition đã encode.
        discretizer: StateDiscretizer — cung cấp num_states, terminal_index và
            bộ đếm clipping tích lũy trong quá trình encode.
        num_actions: int — số action |A| của môi trường.
        config: DPConfig — danh sách sampling_checkpoints cần báo cáo.

    Workflow:
        1. Trích ba mảng int64 states, actions, next_states từ records; tạo mã row
           pair_ids = s * A + a và mã cạnh edge_ids = pair_ids * (N + 1) + s'.
        2. Dùng np.unique(pair_ids, return_counts=True) để vừa lấy số cặp (s,a)
           khác nhau vừa có số lần thăm từng cặp, từ đó tính min/median/max visits.
        3. Tính số ordinary state được hỗ trợ = số row khác nhau chia A, rồi suy
           unsupported_state_percentage = 100 * (N - supported) / N trên toàn grid;
           không đồng nhất toàn bộ bin với tập state reachable được.
        4. Với từng checkpoint trong config, cắt tiền tố records[:min(checkpoint,
           len(records))] và đếm riêng số unique ordinary states, unique pairs,
           unique edges để thấy độ phủ tăng dần theo ngân sách mẫu.
        5. Đếm natural_terminations (terminated=True) và truncations
           (truncated=True nhưng terminated=False), lấy clipped_per_dimension
           và clipping_rate_per_dimension từ discretizer.get_clipping_diagnostics().
        6. Đóng gói toàn bộ số liệu thành CoverageDiagnostics để notebook N06 hiển thị.

    Returns:
        CoverageDiagnostics — tổng số transition, unique ordinary states/pairs/
            edges, thống kê visits, termination/truncation counts, clipping theo
            từng chiều, tỉ lệ state unsupported và checkpoint_coverage.
    """
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    states = np.fromiter((record.state_index for record in records), dtype=np.int64, count=len(records))
    actions = np.fromiter((record.action_index for record in records), dtype=np.int64, count=len(records))
    next_states = np.fromiter(
        (record.next_state_index for record in records), dtype=np.int64, count=len(records)
    )
    pair_ids = states * num_actions + actions
    edge_ids = pair_ids * (num_states + 1) + next_states

    unique_pairs, pair_visit_counts = np.unique(pair_ids, return_counts=True)
    ordinary_states = states[states < terminal_index]
    supported_states = int(np.unique(unique_pairs // num_actions).size)
    unsupported_percentage = 100.0 * (num_states - supported_states) / num_states

    checkpoint_coverage = []
    for checkpoint in config.sampling_checkpoints:
        limit = min(checkpoint, len(records))
        window_states = states[:limit]
        window_ordinary = window_states[window_states < terminal_index]
        checkpoint_coverage.append(
            (
                limit,
                int(np.unique(window_ordinary).size),
                int(np.unique(pair_ids[:limit]).size),
                int(np.unique(edge_ids[:limit]).size),
            )
        )

    clipping = discretizer.get_clipping_diagnostics()
    return CoverageDiagnostics(
        total_transitions=len(records),
        unique_ordinary_states=int(np.unique(ordinary_states).size),
        unique_state_action_pairs=int(unique_pairs.size),
        successor_edges=int(np.unique(edge_ids).size),
        min_visits_per_known_pair=int(pair_visit_counts.min()),
        median_visits_per_known_pair=float(np.median(pair_visit_counts)),
        max_visits_per_known_pair=int(pair_visit_counts.max()),
        natural_terminations=sum(1 for record in records if record.terminated),
        truncations=sum(1 for record in records if record.truncated and not record.terminated),
        clipped_per_dimension=clipping.clipped_per_dimension,
        clipping_rate_per_dimension=clipping.clipping_rate_per_dimension,
        unsupported_state_percentage=unsupported_percentage,
        checkpoint_coverage=tuple(checkpoint_coverage),
    )
