# MDP · Empirical

- **Motivation/Background**: Từ mẫu transition rời rạc, cần dựng một bảng MDP ước lượng `P(s'|s,a)` và `R(s,a)` đủ tin cậy để chạy value/policy iteration, kèm khả năng kiểm tra tính đúng đắn và đánh giá trên dữ liệu held-out.
- **Purpose**: Ước lượng mô hình dạng CSR, băm fingerprint mô hình, validate cấu trúc/xác suất/reward support và đo khả năng dự đoán.
- **Overview Pipeline**: `SamplingResult` + `StateDiscretizer` → `estimate_empirical_mdp()` (đếm visit, successor edge, probability, reward trung bình) → `EmpiricalMDP` + `model_fingerprint()` → `validate_empirical_mdp()` → `assess_model_predictions()` trên mẫu held-out.
- **Detailed Plan**: Trách nhiệm từng file; layout CSR; quy ước cặp chưa biết; các invariant được validate.
- **References**: [MDP package](../README.md), [Sampling](../sampling/README.md), [Contracts](../../contracts/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>◈ CSR MODEL · VALIDATION · HELD-OUT PREDICTION</strong></div>

## 1. Kiến trúc

```text
mdp/empirical/
├─ __init__.py    # re-export API ổn định
├─ fingerprint.py # model_fingerprint
├── estimation.py # resolve_action_count, estimate_empirical_mdp
├─ validation.py  # validate_empirical_mdp
└─ prediction.py  # assess_model_predictions
```

`empirical_model.py` ở cấp `mdp/` là facade tương thích ngược, re-export 3 hàm public.

## 2. Cấu trúc dữ liệu `EmpiricalMDP`

Mô hình thưa theo CSR (Compressed Sparse Row) trên không gian `(state, action)`:

| Field | Ý nghĩa |
|---|---|
| `num_states`, `num_actions`, `terminal_index` | Kích thước; `terminal_index == num_states`. |
| `row_offsets` | `int64[num_states*num_actions + 1]`; edge của row `r` là `row_offsets[r]:row_offsets[r+1]`. |
| `successor_indices`, `probabilities`, `transition_counts` | Song song theo edge: `s'`, `P(s'|s,a)`, số lần đếm. |
| `visit_counts` | `int64[num_states, num_actions]` — số lần cặp `(s,a)` xuất hiện. |
| `expected_rewards` | `float64[num_states, num_actions]`; `NaN` ở cặp chưa biết. |
| `known_action_mask` | `bool`, đúng khi `visit_counts > 0`. |
| `spec_fingerprint`, `environment_fingerprint`, `model_fingerprint`, `sampling_metadata` | Truy vết nguồn gốc. |

Row `r = s * num_actions + a` có `sum(P) == 1` và `sum(transition_counts) == visit_counts[s, a]`.

## 3. Từng file

### `fingerprint.py`

`model_fingerprint(...)` băm SHA-256 theo thứ tự: `(num_states, num_actions, terminal_index)` dạng `int64`, rồi từng mảng (`successor_indices`, `probabilities`, `transition_counts`, `visit_counts`, `expected_rewards` với `NaN → -1e9`), cuối cùng là `spec_fingerprint`. Nhờ vậy hai model giống hệt nhau luôn có cùng fingerprint, còn khác dữ liệu thì khác hash.

### `estimation.py`

- `resolve_action_count(samples, records, action_count)`: ưu tiên tham số truyền vào, rồi `run_metadata.configuration["action_count"]`, rồi `gym.make(env).action_space.n`, cuối cùng là `max(action) + 1`.
- `estimate_empirical_mdp(samples, discretizer, action_count=None)`:
  1. Kiểm tra `samples.spec_fingerprint == discretizer.fingerprint`, mẫu không rỗng.
  2. Kiểm tra mọi chỉ số `state`, `action`, `next_state` nằm trong biên; `next_state` được phép bằng `terminal_index`.
  3. `visit_counts = bincount(row_ids)`, `reward_sums = bincount(row_ids, weights=rewards)`.
  4. Gom edge duy nhất `(row, successor)` ⇒ `probabilities = edge_counts / visit_counts[row]`; `expected_rewards = reward_sums / visit_counts` (NaN khi chưa thăm).
  5. Dựng `row_offsets` bằng `cumsum`, băm fingerprint và trả `EmpiricalMDP`.

### `validation.py`

`validate_empirical_mdp(model)` trả `ModelValidationReport(is_valid, known_row_count, unknown_row_count, max_row_sum_error, count_conservation_error, issues)`. Các kiểm tra:

- `terminal_index == num_states`; shape `row_offsets == (row_count + 1,)`; shape các mảng edge khớp nhau.
- `row_offsets` bắt đầu 0, kết thúc đúng số edge, không giảm; successor trong `[0, terminal_index]`.
- Shape `visit_counts`, `expected_rewards`, `known_action_mask`; mask khớp `visit_counts > 0`.
- Tổng `transition_counts` mỗi row bằng `visit_counts`; `row_offsets` phủ đủ edge.
- Probability hữu hạn, không âm, mỗi row đã biết cộng lại bằng 1 (sai số ≤ `1e-9`).
- Reward của cặp đã biết phải hữu hạn; cặp chưa biết không được mang reward.

Nếu vi phạm ở mức cấu trúc, hàm trả sớm để tránh đánh giá mảng sai shape.

### `prediction.py`

`assess_model_predictions(model, heldout_samples)` đo trên dữ liệu không dùng để fit:

- Kiểm tra fingerprint khớp và held-out không rỗng.
- Với mỗi transition: cặp ngoài range hoặc chưa biết ⇒ ghi `unsupported`; ngược lại tăng `covered_pairs`, tìm successor thật trong row để đo xác suất được gán, và so reward kỳ vọng với reward quan sát.
- Trả `ModelPredictionReport(covered_pair_rate, successor_support_rate, mean_assigned_probability, mean_reward_absolute_error, unsupported_observations)`.

## 4. Invariant

1. Cặp chưa thăm: `known_action_mask=False`, reward là `NaN`, không có edge.
2. Mọi row đã biết có tổng xác suất bằng 1.
3. `model_fingerprint` tất định với cùng dữ liệu và khác khi dữ liệu khác.
4. Held-out assessment yêu cầu cùng `spec_fingerprint` với model.

**Liên kết:** [MDP package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
