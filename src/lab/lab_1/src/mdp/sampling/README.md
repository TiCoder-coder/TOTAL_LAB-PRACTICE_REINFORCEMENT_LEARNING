# MDP · Sampling

- **Motivation/Background**: Để ước lượng MDP bằng mô hình, cần dữ liệu chuyển trạng thái thật từ môi trường. Thư mục này roll out policy ngẫu nhiên, ghi lại từng transition, rời rạc hóa và đo độ phủ.
- **Purpose**: Sinh seed tất định, mã hóa transition thô thành record rời rạc, tính coverage diagnostics và điều phối collection dưới hard cap.
- **Overview Pipeline**: `EnvironmentConfig` + `DPConfig` → `build_seed_schedule()` (SeedSequence từ master seed) → `run_episodes()` với transition sink → `encode_transitions()` → `compute_coverage()` → `SamplingResult` kèm `RunMetadata`.
- **Detailed Plan**: Trách nhiệm từng file; cap/cutoff; seed reproducibility; định nghĩa coverage.
- **References**: [MDP package](../README.md), [Discretization](../discretization/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>◷ SEED SCHEDULE · ENCODING · COVERAGE · COLLECTION</strong></div>

## 1. Kiến trúc

```text
mdp/sampling/
├─ __init__.py   # re-export API ổn định
├─ seeds.py      # stable_identifier, build_seed_schedule, episode_budget
├─ encoding.py   # encode_transitions
├─ coverage.py   # compute_coverage
└─ collection.py # _SampleCapReached, collect_transitions
```

## 2. Từng file

### `seeds.py`

| Hàm | Vai trò |
|---|---|
| `stable_identifier(text)` | Băm SHA-256 chuỗi, lấy 4 byte đầu thành số nguyên 32-bit. Dùng để biến tên stream/env thành thành phần seed. |
| `build_seed_schedule(env_config, dp_config, env_id, episode_count)` | Tạo `np.random.SeedSequence([master_seed, id(stream_name), id(env_id)])`, sinh `2 * episode_count` giá trị `uint32`, ghép đôi thành `EpisodeSeeds(reset_seed, action_seed)`. Trả `SeedSchedule` với `policy_id="random"`. |
| `episode_budget(episodes_per_environment, cap)` | Trả `max(episodes_per_environment, cap)`; raise nếu số episode không dương. |

Cùng master seed + stream + env ⇒ cùng schedule. Đây là cơ sở tái lập của toàn bộ pipeline.

### `encoding.py`

`encode_transitions(raw, discretizer)` chuyển `RawTransition` → `TransitionRecord`:

- `state_index = discretizer.encode(observation)`.
- Nếu `terminated` thì `next_state_index = discretizer.terminal_index` (sentinel hấp thụ), ngược lại encode `next_observation`.
- Giữ `reward`, `truncated`, `episode_index`, `step_index`; gán `sample_id` tăng dần theo thứ tự thu.

### `coverage.py`

`compute_coverage(records, discretizer, num_actions, config)` tính `CoverageDiagnostics`:

- `unique_ordinary_states`, `unique_state_action_pairs`, `successor_edges` (cặp `(s, a, s')` duy nhất).
- Thống kê lượt thăm mỗi cặp: min / median / max.
- `natural_terminations` và `truncations` (chỉ đếm truncation không kèm termination).
- `clipping_*` lấy từ `discretizer.get_clipping_diagnostics()`.
- `unsupported_state_percentage = 100 * (num_states - supported) / num_states`.
- `checkpoint_coverage`: với từng checkpoint trong config, tuple `(limit, unique states, unique pairs, unique edges)` tính trên tiền tố dữ liệu.

### `collection.py`

`collect_transitions(env_config, discretizer, dp_config, env_id=None, episodes_per_environment=100)`:

1. Chọn env mục tiêu (mặc định env đầu tiên), tính episode budget, dựng schedule.
2. Policy ngẫu nhiên với `action_count = 2` (CartPole) hoặc `3` (MountainCar).
3. Sink gom `RawTransition`; khi đạt `sampling_hard_cap` thì raise `_SampleCapReached` để dừng giữa episode.
4. Encode, tính coverage, dựng `RunMetadata` (config, fingerprint, seed streams, `execution_status="completed_with_cutoff"` khi bị cắt) và trả `SamplingResult`.

## 3. Invariant

1. `len(transitions) <= sampling_hard_cap`; `collection_cutoff` đúng bằng việc có cắt hay không.
2. `spec_fingerprint` của kết quả bằng `discretizer.fingerprint` — bước estimate sau đó sẽ kiểm tra lại.
3. Reward được giữ nguyên bởi environment; sampler không tự bịa reward.
4. Mọi seed trong schedule là số nguyên không âm và tái lập được từ master seed.

**Liên kết:** [MDP package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
