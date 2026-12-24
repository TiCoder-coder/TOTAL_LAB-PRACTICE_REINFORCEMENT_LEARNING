"""Maximum-likelihood estimation of the empirical MDP from sampled transitions."""

from __future__ import annotations

import hashlib

import gymnasium as gym
import numpy as np

from ...contracts import EmpiricalMDP, SamplingResult
from .fingerprint import model_fingerprint


def resolve_action_count(samples: SamplingResult, records: tuple, action_count: int | None) -> int:
    """Xác định kích thước không gian action |A| cho bước ước lượng model.

    Args:
        samples: SamplingResult — chứa run_metadata.configuration và environment_id.
        records: tuple — samples.transitions, dùng làm nguồn suy luận cuối cùng.
        action_count: int | None = None — giá trị do caller truyền, được ưu tiên.

    Workflow:
        1. Nếu action_count được truyền, kiểm tra là int dương rồi trả ngay;
           sai kiểu hoặc <= 0 thì raise ValueError.
        2. Nếu metadata ghi rõ configuration["action_count"], lấy giá trị đó.
        3. Nếu có environment_id, thử gym.make(environment_id) để đọc
           action_space.n, luôn đóng env trong finally và bỏ qua nếu env không
           tạo được (tránh chặn ước lượng khi chạy offline).
        4. Dự phòng cuối lấy max(action_index trên records) + 1.

    Returns:
        int — số action > 0 dùng để tạo row_id = s * A + a và mảng (N, A).
    """
    if action_count is not None:
        if type(action_count) is not int or action_count <= 0:
            raise ValueError("action_count must be a positive integer")
        return action_count
    meta_cfg = samples.run_metadata.configuration if samples.run_metadata is not None else {}
    if isinstance(meta_cfg, dict) and "action_count" in meta_cfg:
        return int(meta_cfg["action_count"])
    if samples.environment_id:
        try:
            env = gym.make(samples.environment_id)
            try:
                if isinstance(env.action_space, gym.spaces.Discrete):
                    return int(env.action_space.n)
            finally:
                env.close()
        except Exception:
            pass
    return max(record.action_index for record in records) + 1


def estimate_empirical_mdp(
    samples: SamplingResult,
    discretizer,
    action_count: int | None = None,
) -> EmpiricalMDP:
    """Pipeline ước lượng Model-Based MDP: tính P_hat(s'|s,a) và R_hat(s,a) dạng CSR.

    Args:
        samples: SamplingResult — đầu ra của collect_transitions, gồm
            transitions: tuple[TransitionRecord, ...] và spec_fingerprint.
        discretizer: StateDiscretizer — cung cấp num_states, terminal_index = N
            và fingerprint của discretization spec.
        action_count: int | None = None — |A|, tự resolve nếu không truyền.

    Workflow:
        1. Kiểm tra samples.spec_fingerprint == discretizer.fingerprint; nếu lệch
           thì raise ValueError vì transition đã encode bằng spec khác không thể
           dùng chung chỉ số state. Kiểm tra samples.transitions không rỗng.
        2. Lấy num_states = N, terminal_index = N, resolve_action_count(...)
           → num_actions = A, và row_count = N * A.
        3. Trích bốn mảng song song states, actions, next_states, rewards từ
           từng TransitionRecord; kiểm tra state ∈ [0, N), action ∈ [0, A),
           next_state ∈ [0, N] (cho phép N là terminal sentinel), sai thì raise ValueError.
        4. Tính row_ids = states * A + actions, rồi dùng np.bincount để được:
           - visit_counts = N(s,a): số lần thực hiện action a tại state s;
           - reward_sums = tổng reward thu được trên từng row (s,a).
        5. Ghép row_ids với next_states thành edge_ids = row_ids * (N+1) + s';
           np.unique(edge_ids, return_counts=True) cho các cạnh (s,a,s') khác
           nhau và edge_counts = N(s,a,s'); tách ngược lại thành edge_rows và
           edge_successors. Đây chính là sa_counts theo từng successor.
        6. Dựng layout CSR: edges_per_row = bincount(edge_rows, minlength=row_count),
           row_offsets = cumsum(edges_per_row) với phần tử đầu 0; edge của row r
           nằm trong [row_offsets[r], row_offsets[r+1]) trên ba mảng song song
           successor_indices, probabilities, transition_counts — không tạo tensor
           dày (N, A, N) tốn ~1,6 GB với N = 10.000, A = 2.
        7. Ước lượng xác suất chuyển trạng thái MLE:
           probabilities = edge_counts / visit_counts[edge_rows], tức
           P_hat(s'|s,a) = N(s,a,s') / N(s,a); mỗi row đã biết tự động có tổng 1.
        8. Ước lượng hàm phần thưởng: known_action_mask = (visit_counts > 0)
           reshape (N, A); khởi tạo expected_rewards = np.full(row_count, np.nan)
           rồi chỉ điền reward_sums / visit_counts tại known_rows, tức
           R_hat(s,a) = mean(reward | s,a); cặp chưa thăm giữ NaN, không bịa reward.
        9. Tính environment_fingerprint từ environment_id và gọi
           model_fingerprint(...) băm toàn bộ nội dung model kèm spec_fingerprint
           để Value Iteration, Policy Iteration và evaluation xác nhận cùng một model.
        10. Đóng gói mọi mảng và metadata thành một EmpiricalMDP duy nhất trả về.

    Returns:
        EmpiricalMDP — sparse model gồm row_offsets: NDArray[np.int64],
            successor_indices: NDArray[np.int64], probabilities: NDArray[np.float64],
            transition_counts: NDArray[np.int64], visit_counts: NDArray[np.int64]
            (chính là sa_counts dạng (N, A)), expected_rewards: NDArray[np.float64]
            (chính là R_hat dạng (N, A), NaN ở cặp chưa biết),
            known_action_mask: NDArray[np.bool_], spec_fingerprint,
            environment_fingerprint, model_fingerprint, sampling_metadata.
    """
    if samples.spec_fingerprint != discretizer.fingerprint:
        raise ValueError("samples spec_fingerprint does not match discretizer fingerprint")
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    records = samples.transitions
    if not records:
        raise ValueError("samples must contain at least one transition")

    num_actions = resolve_action_count(samples, records, action_count)
    row_count = num_states * num_actions
    states = np.fromiter((record.state_index for record in records), dtype=np.int64, count=len(records))
    actions = np.fromiter((record.action_index for record in records), dtype=np.int64, count=len(records))
    next_states = np.fromiter(
        (record.next_state_index for record in records), dtype=np.int64, count=len(records)
    )
    rewards = np.fromiter((record.reward for record in records), dtype=np.float64, count=len(records))

    if states.min() < 0 or states.max() >= num_states:
        raise ValueError("transition state_index out of discretizer bounds")
    if actions.min() < 0 or actions.max() >= num_actions:
        raise ValueError("transition action_index out of bounds")
    if next_states.min() < 0 or next_states.max() > terminal_index:
        raise ValueError("transition next_state_index out of discretizer bounds")

    row_ids = states * num_actions + actions
    visit_counts = np.bincount(row_ids, minlength=row_count).astype(np.int64)
    reward_sums = np.bincount(row_ids, weights=rewards, minlength=row_count)

    edge_ids = row_ids * (num_states + 1) + next_states
    unique_edges, edge_counts = np.unique(edge_ids, return_counts=True)
    edge_rows = unique_edges // (num_states + 1)
    edge_successors = unique_edges % (num_states + 1)

    edges_per_row = np.bincount(edge_rows, minlength=row_count)
    row_offsets = np.zeros(row_count + 1, dtype=np.int64)
    np.cumsum(edges_per_row, out=row_offsets[1:])

    probabilities = edge_counts.astype(np.float64) / visit_counts[edge_rows]

    known_action_mask = (visit_counts > 0).reshape(num_states, num_actions)
    expected_rewards = np.full(row_count, np.nan, dtype=np.float64)
    known_rows = visit_counts > 0
    expected_rewards[known_rows] = reward_sums[known_rows] / visit_counts[known_rows]
    expected_rewards = expected_rewards.reshape(num_states, num_actions)

    environment_fingerprint = hashlib.sha256(samples.environment_id.encode("utf-8")).hexdigest()
    model_fp = model_fingerprint(
        num_states,
        num_actions,
        terminal_index,
        edge_successors,
        probabilities,
        edge_counts,
        visit_counts,
        expected_rewards,
        samples.spec_fingerprint,
    )

    return EmpiricalMDP(
        num_states=num_states,
        num_actions=num_actions,
        terminal_index=terminal_index,
        row_offsets=row_offsets,
        successor_indices=edge_successors.astype(np.int64),
        probabilities=probabilities,
        transition_counts=edge_counts.astype(np.int64),
        visit_counts=visit_counts.reshape(num_states, num_actions),
        expected_rewards=expected_rewards,
        known_action_mask=known_action_mask,
        spec_fingerprint=samples.spec_fingerprint,
        environment_fingerprint=environment_fingerprint,
        model_fingerprint=model_fp,
        sampling_metadata=samples.run_metadata,
    )
