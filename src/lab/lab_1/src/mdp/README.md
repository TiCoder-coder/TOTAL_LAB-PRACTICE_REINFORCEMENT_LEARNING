# mdp/ — Đặc tả MDP, rời rạc hóa, lấy mẫu và mô hình thực nghiệm

- **Motivation/Background**: CartPole có observation liên tục trong khi Dynamic Programming dạng bảng cần state hữu hạn cùng transition/reward model. Package này chuyển bài toán liên tục thành MDP rời rạc, ước lượng model từ dữ liệu tương tác, và đánh giá độ tin cậy của model.
- **Purpose**: Mô tả MDP nguồn; ánh xạ observation → state index; thu transition mẫu; ước lượng empirical MDP sparse; kiểm định cấu trúc và dự đoán.
- **Overview Pipeline**: `MDPSpecification` → `StateDiscretizer` → `collect_transitions` → `SamplingResult` → `estimate_empirical_mdp` → `EmpiricalMDP` → `validate_empirical_mdp` / `assess_model_predictions`.
- **Detailed Plan**: Trách nhiệm; file; từng API; công thức và invariant; lỗi; giới hạn.
- **References**: [`specification.py`](specification.py), [`discretization.py`](discretization.py), [`sampling.py`](sampling.py), [`empirical_model.py`](empirical_model.py), [`contracts.py`](../contracts.py).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Tầng lõi biến tương tác environment thành dữ liệu dạng bảng và model xác suất. Không import evaluation, visualization hay notebook. Được phép dùng core `environments`, `experiments` (episode runner), `agents`, NumPy và Gymnasium.

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`specification.py`](specification.py) | Mô tả MDP CartPole (state components, action, reward, termination, objective) |
| [`discretization.py`](discretization.py) | `StateDiscretizer`, spec/report, fingerprint |
| [`sampling.py`](sampling.py) | Thu transition mẫu bằng Random policy, coverage diagnostics |
| [`empirical_model.py`](empirical_model.py) | Ước lượng model sparse, validation và predictive assessment |

## 3. specification.py

### Kiểu dữ liệu

- `StateComponentSpec`: `name`, `meaning`, `unit`, `low`, `high`.
- `MDPSpecification`: `env_id`, `state_components`, `state_space_is_continuous`, `action_space_values`, `action_descriptions`, `transition_model_note`, `reward_rule`, `termination_rule`, `truncation_rule`, `planning_gamma`, `planning_objective`, `evaluation_objective`.

### `describe_cartpole_mdp(info: EnvironmentInfo, gamma: float) -> MDPSpecification`

- Yêu cầu `0 ≤ gamma < 1` và observation shape `(4,)`.
- Ghép tên/đơn vị/bounds từ `EnvironmentInfo` với ý nghĩa 4 thành phần: cart position, cart velocity, pole angle, pole angular velocity.
- Ghi rõ `transition_model_note`: dynamics của simulator được ước lượng từ mẫu, không trích từ phương trình nội bộ.
- Phân biệt `planning_objective` (discounted expected return theo `gamma`) và `evaluation_objective` (undiscounted episode return thực tế).

## 4. discretization.py

### Kiểu dữ liệu

| Kiểu | Field chính |
|---|---|
| `DiscretizationSpec` | `dimension_names`, `units`, `bins`, `edges` (4 mảng), `index_order`, `overflow_strategy`, `num_states`, `terminal_index`, `schema_version`, `fingerprint` |
| `ClippingDiagnostics` | `total_observations`, `clipped_per_dimension`, `clipping_rate_per_dimension` |
| `DiscretizationReport` | `spec`, `bin_widths`, `total_value_array_size`, `cardinality_comparison` |

### `StateDiscretizer`

| Method | Việc làm |
|---|---|
| `encode_readonly(observation)` | Encode không ghi clipping counter; dùng cho policy adapter |
| `encode_tuple(observation)` | Encode có kiểm tra và ghi clipping counter |
| `encode(observation)` | `flatten(encode_tuple(...))` |
| `flatten(bin_indices)` | Ghép 4 index theo C-order thành index 1 chiều |
| `unflatten(state_index)` | Tách index 1 chiều thành tuple 4 bin |
| `get_clipping_diagnostics()` | Tỉ lệ clipping tích lũy theo chiều |
| properties | `spec`, `num_states`, `terminal_index`, `fingerprint` |

Cách encode một chiều (`d`):

1. Clip giá trị vào `[edge[0], edge[-1]]`.
2. Nếu `val == high`: `idx = bins[d] - 1`.
3. Ngược lại: `idx = searchsorted(edges, val, side="right") - 1`, rồi kẹp vào `[0, bins[d]-1]`.

`flatten` với bins `(b0,b1,b2,b3)` tính `((b0*b1 + i0)*b2 + i1)*b3 + i2`... theo thứ tự C, tức `flat = ((i0*n1 + i1)*n2 + i2)*n3 + i3`.

### `build_discretizer(config) -> StateDiscretizer`

- Mỗi chiều tạo `n_bins + 1` edges đều nhau bằng `np.linspace` trên range tương ứng.
- Yêu cầu edges hữu hạn và tăng nghiêm ngặt.
- `num_states = prod(bins)`; `terminal_index = num_states`.
- Fingerprint = SHA-256 của JSON canonical (sort keys) gồm dimension names, units, bins, edges, index order, overflow strategy, schema version.

### `describe_discretization(discretizer) -> DiscretizationReport`

Tính bin width mỗi chiều, kích thước mảng value (`num_states + 1`), và so sánh cardinality `k^4` với `k ∈ {5, 10, 20}` để thấy tăng trưởng state space.

## 5. sampling.py

### `collect_transitions(environment_config, discretizer, config, env_id=None, episodes_per_environment=100) -> SamplingResult`

1. Chọn `env_id` (mặc định env đầu tiên), tạo Random policy với action count theo env.
2. `_build_seed_schedule`: `SeedSequence([master_seed, stable_id(seed_stream_name), stable_id(env_id)])`, sinh cặp `(reset_seed, action_seed)` cho từng episode.
3. Chạy `run_episodes` với `transition_sink`; sink ném `_SampleCapReached` khi đạt `sampling_hard_cap`.
4. `_encode_transitions`: encode observation; nếu `terminated` thì next state = terminal sentinel, nếu chỉ `truncated` thì giữ next observation thường.
5. `_coverage`: đếm state thường, cặp state-action, successor edges, phân phối visits, termination/truncation, clipping, phần trăm state không được hỗ trợ, và coverage tại từng checkpoint.
6. Tạo `RunMetadata` (runtime versions, configuration, configuration fingerprint, seed streams, execution status, stop reason).

### Helper nội bộ

- `_stable_identifier(value)`: 4 byte đầu của SHA-256, dùng cho seed derivation.
- `_episode_budget(n, cap)`: `max(n, cap)`.
- `_SampleCapReached`: exception điều khiển cutoff.

## 6. empirical_model.py

### `estimate_empirical_mdp(samples, discretizer, action_count=None) -> EmpiricalMDP`

- Yêu cầu `samples.spec_fingerprint == discretizer.fingerprint`.
- `_resolve_action_count`: ưu tiên tham số, rồi metadata, rồi Gymnasium action space, cuối cùng là `max(action_index)+1`.
- Đếm visits mỗi row `state*num_actions + action`; cộng reward; đếm edge `(row, next_state)`.
- Dựng CSR-like: `row_offsets`, `successor_indices`, `probabilities = edge_count / visits`, `transition_counts`, `visit_counts`, `expected_rewards`, `known_action_mask = visits > 0`.
- Row chưa biết: mask `False`, reward estimate `NaN` (không gán giá trị giả).
- `model_fingerprint` = hash các mảng model + spec fingerprint.

### `validate_empirical_mdp(model) -> ModelValidationReport`

Kiểm tra: terminal index bằng `num_states`; shape arrays; `row_offsets` bắt đầu 0, kết thúc bằng số edge, không giảm; successor trong bounds; mask khớp `visit_counts > 0`; tổng transition count mỗi row bằng visit count; probability hữu hạn không âm; known row cộng xác suất bằng 1 (sai số `≤ 1e-9`); reward chỉ hữu hạn trên known pair.

### `assess_model_predictions(model, heldout_samples) -> ModelPredictionReport`

Đi qua từng transition held-out: bỏ qua pair ngoài range hoặc chưa biết; đếm `covered_pairs`, `successor_hits`, xác suất được gán cho successor thực, sai số reward tuyệt đối; ghi các observation không được hỗ trợ. Là diagnostics theo phân phối validation, không chứng minh model đúng trên mọi state.

## 7. Invariant quan trọng

```text
- terminal sentinel = num_states, nằm ngoài ordinary range, không có action row.
- unknown state-action không có probability hay reward giả.
- đổi bins, ranges, index order hay schema -> đổi spec fingerprint -> model/policy cũ không tương thích.
- terminated -> next state = terminal; truncated đơn thuần -> next state thường.
```

## 8. Lỗi thường gặp

| Tình huống | Kết quả |
|---|---|
| Observation sai shape hoặc có giá trị không hữu hạn | `ValueError` |
| `gamma` ngoài `[0, 1)` | `ValueError` |
| `samples.spec_fingerprint` lệch discretizer/model | `ValueError` |
| Sampling rỗng hoặc action index ngoài bounds | `ValueError` |
| Edges không tăng nghiêm ngặt | `ValueError` |

## 9. Giới hạn

Discretization và clipping chỉ là xấp xỉ observation space liên tục. Empirical model phụ thuộc số mẫu hữu hạn của Random policy; coverage không đồng nghĩa đã mô hình hóa toàn bộ state space.
