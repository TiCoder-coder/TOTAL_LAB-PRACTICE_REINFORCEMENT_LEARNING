# evaluation/ — Metrics, adapter và so sánh policy

- **Motivation/Background**: Kết quả planning và rollout chỉ có nghĩa khi được tóm tắt, so sánh và đánh giá theo cùng một protocol seed. Package này chuẩn hóa metrics và cách đánh giá công bằng giữa Random, Value Iteration và Policy Iteration.
- **Purpose**: Chuyển `DPResult` thành policy chạy được trên environment, rollout các policy với seed công bằng, và tổng hợp thành bảng/so sánh.
- **Overview Pipeline**: `DPResult` + `EmpiricalMDP` → `DiscretePolicyAdapter` → `compare_policies` → `ComparisonResult`; song song `compare_planning_results` cho VI vs PI.
- **Detailed Plan**: Trách nhiệm; file; metrics; adapter; protocol evaluation; fairness; lỗi.
- **References**: [`metrics.py`](metrics.py), [`policy_adapter.py`](policy_adapter.py), [`evaluate_rollouts.py`](evaluate_rollouts.py), [`contracts.py`](../contracts.py), [`evaluation_config.py`](../../config/evaluation_config.py).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Tổng hợp kết quả đo và đánh giá policy bằng rollout thật. Không định nghĩa solver, không vẽ hình, không import notebook hay visualization.

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`metrics.py`](metrics.py) | Summary thống kê, rolling mean, so sánh planning, bảng và comparison summary |
| [`policy_adapter.py`](policy_adapter.py) | Bọc policy DP để chạy trên environment liên tục |
| [`evaluate_rollouts.py`](evaluate_rollouts.py) | Protocol đánh giá công bằng Random vs VI vs PI |

## 3. metrics.py

| Hàm | Input | Output | Ghi chú |
|---|---|---|---|
| `summarize_episodes(episodes)` | `Sequence[EpisodeResult]` | `EpisodeSummary` | Sample SD `ddof=1`; cần ≥ 2 episode |
| `rolling_mean(values, window)` | mảng 1 chiều, cửa sổ dương | mảng | Đầu dãy dùng số quan sát hiện có, không padding |
| `compare_planning_results(vi, pi, tolerance=1e-6)` | hai `DPResult` | `PlanningComparison` | Yêu cầu cùng model/spec fingerprint và gamma |
| `format_metric(value, digits=4)` | số hoặc `None` | chuỗi | `None` → `NOT_APPLICABLE` |
| `summarize_evaluation(...)` | policy id, episodes, fallback, fingerprints, metadata | `EvaluationResult` | Tính fallback frequency nếu có |
| `build_comparison_table(evaluations)` | đúng 3 `EvaluationResult` | `(header, rows)` | Bảng metrics |
| `comparison_summary(evaluations)` | đúng 3 `EvaluationResult` | `dict[str, float]` | Best/worst/spread, hiệu số và phần trăm cải thiện |
| `assemble_comparison(...)` | evaluations, env id, fingerprints, metadata | `ComparisonResult` | Ghép bảng + summary |

`compare_planning_results` tạo `PlanningComparison` gồm `max_value_difference`, `policy_difference_count`, `agreed_within_tolerance`, `faster_algorithm` và `metrics_table`.

## 4. policy_adapter.py

### `DiscretePolicyAdapter` (dataclass)

| Field | Ý nghĩa |
|---|---|
| `result` | `DPResult` |
| `model` | `EmpiricalMDP` |
| `discretizer` | Đối tượng có `encode_readonly`, `fingerprint`, `terminal_index` |
| `policy_id` | Tên policy |
| `action_count` | Phải bằng `model.num_actions` |
| `fallback_strategy` | Chỉ hỗ trợ `"uniform_random"` |
| `fallback_steps` | Bộ đếm, khởi tạo 0 |

`__post_init__` kiểm tra khớp fingerprint model/spec/discretizer, terminal index, shape policy `(num_states+1,)`, action count và các action policy chọn đều được model hỗ trợ.

`__call__(observation, rng)`:

1. `state = discretizer.encode_readonly(observation)`.
2. Nếu action của policy tại state `>= 0` và được model hỗ trợ → trả action đó.
3. Ngược lại tăng `fallback_steps` và trả action đều ngẫu nhiên.

### `make_dp_policy(...)` và `policy_fingerprint(result)`

Factory tạo adapter; fingerprint băm algorithm id, mảng policy, model fingerprint, spec fingerprint.

## 5. evaluate_rollouts.py

### `compare_policies(model, vi_result, pi_result, discretizer, environment_config, dp_config, evaluation_config) -> ComparisonResult`

Điều kiện: `env_id == "CartPole-v1"`, env được cấu hình, gamma của VI/PI khớp `dp_config`, spec fingerprint khớp discretizer, `DPResult` đúng algorithm và model.

Fairness protocol:

- **Reset seeds**: chung và cùng thứ tự cho mọi policy (`SeedSequence([master_seed, stable_id(seed_stream), stable_id(env_id)])`).
- **Action seeds**: riêng theo policy (`SeedSequence([master_seed, stable_id(action_seed_prefix), stable_id(env_id), stable_id(policy_id)])`).
- Random policy không có fallback (`None`); DP policy tổng hợp `fallback_steps` từ episodes và đối chiếu với adapter.
- Tất cả policy phải chạy trong cùng một environment.

Helper: `_stable_identifier`, `_evaluation_seed_schedule`, `_seed_fingerprint`, `_protocol_fingerprint`, `_validate_dp_result`, `_make_metadata`.

## 6. Kiểu dữ liệu liên quan

`EpisodeSummary`, `PlanningComparison`, `EvaluationResult`, `ComparisonResult` trong [`contracts.py`](../contracts.py).

## 7. Diễn giải thống kê

- Sample SD mô tả biến thiên giữa các episode trong **một** lượt chạy, không ước lượng biến thiên giữa nhiều lượt độc lập.
- Reset seed chung tạo episode ghép cặp, nhưng một evaluation run vẫn chỉ là một lượt.
- Không có kiểm định ý nghĩa thống kê hay kết luận đa seed.

## 8. Lỗi

| Tình huống | Kết quả |
|---|---|
| env không phải CartPole trong `compare_policies` | `ValueError` |
| Fingerprint/gamma lệch | `ValueError` |
| Bảng/summary không đúng 3 evaluation | `ValueError` |
| Policy chọn action model không hỗ trợ khi khởi tạo adapter | `ValueError` |
| Fallback đếm lệch giữa `EpisodeResult` và adapter | `ValueError` |
| Các policy chạy ở environment khác nhau | `ValueError` |
