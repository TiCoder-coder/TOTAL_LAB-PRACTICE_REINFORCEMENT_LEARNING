# Experiments · Runner

- **Motivation/Background**: Chạy một episode tưởng đơn giản nhưng chứa nhiều bất biến dễ vỡ: seed tái lập, policy trả action hợp lệ, reward hữu hạn, cờ terminated/truncated đúng kiểu. Tách riêng giúp các experiment (baseline, evaluation) tái dùng cùng một vòng lặp đã được kiểm soát.
- **Purpose**: Thực thi một episode với instrumentation an toàn và chạy một loạt episode theo seed schedule trên một environment instance.
- **Overview Pipeline**: `SeedSchedule` + `Policy` → `run_episodes()` (tạo env qua factory, đóng env trong `finally`) → `run_episode()` cho từng seed → `EpisodeResult[]` (+ `RawTransition` gửi vào sink nếu có).
- **Detailed Plan**: Trách nhiệm từng file; các kiểm tra runtime; hợp đồng với policy và sink.
- **References**: [Experiments package](../README.md), [Contracts](../../contracts/README.md), [Environments](../../environments/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>▶ SINGLE EPISODE · BATCH RUN · RUNTIME GUARDS</strong></div>

## 1. Kiến trúc

```text
experiments/runner/
├─ __init__.py   # re-export run_episode, run_episodes
├─ validation.py # validate_seeds, policy_id, fallback_count, observation_snapshot
├─ episode.py    # run_episode
└─ batch.py      # run_episodes
```

`experiments/episode_runner.py` là facade tương thích ngược.

## 2. Từng file

### `validation.py`

| Hàm | Vai trò |
|---|---|
| `validate_seeds(seeds)` | `reset_seed` và `action_seed` phải là `int` thuần, không âm. |
| `policy_id(policy)` | Policy phải có `policy_id` là chuỗi khác rỗng. |
| `fallback_count(policy)` | Đọc instrumentation tùy chọn `fallback_steps`: `None` hoặc int không âm. |
| `observation_snapshot(observation)` | Copy, yêu cầu mảng 1-D số và hữu hạn. |

### `episode.py` — `run_episode(env, policy, seeds, episode_index, transition_sink=None)`

1. Validate `episode_index` và seeds; đọc `policy_id`, `fallback_count` ban đầu.
2. `env.reset(seed=seeds.reset_seed)`; RNG hành động = `default_rng(seeds.action_seed)`.
3. Lặp tới khi `terminated or truncated`:
   - Đưa bản observation **read-only** cho policy (policy không thể sửa state nội bộ).
   - Action phải là int thật (không bool), thuộc `env.action_space`.
   - `fallback_steps` chỉ được giữ nguyên hoặc tăng đúng 1 mỗi quyết định; không được đổi từ `None` sang int giữa episode.
   - `env.step(action)`; cờ phải là bool/bool_; reward phải hữu hạn; return tích lũy phải hữu hạn.
   - Nếu có sink: gửi `RawTransition` (observation bản copy, seeds, cờ, step index).
4. Trả `EpisodeResult` gồm return, length, cờ, `fallback_steps = cuối - đầu`.

### `batch.py` — `run_episodes(env_id, policy, environment_config, seeds, transition_sink=None)`

- Kiểm tra schedule khớp `env_id` và `policy_id`, stream name khác rỗng, có ít nhất một episode, mọi seeds hợp lệ.
- Tạo đúng một env qua `make_environment`, chạy mọi episode, `env.close()` trong `finally`.

## 3. Invariant

1. **Tái lập**: cùng seeds + policy tất định ⇒ cùng return/length.
2. **Cách ly policy**: policy chỉ thấy bản copy read-only.
3. **Không rò rỉ env**: luôn `close()` kể cả khi raise.
4. **Instrumentation trung thực**: `fallback_steps` là hiệu số đếm, không tự đặt.

**Liên kết:** [Experiments package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
