# experiments/ — Chạy episode và baseline

- **Motivation/Background**: Một vòng lặp episode đúng đắn (seed, kiểm tra action, tích lũy reward, đóng environment) cần dùng chung cho baseline, sampling và evaluation. Tách nó khỏi các policy cụ thể giữ tính tái lập và tránh mỗi thí nghiệm tự viết lại vòng lặp.
- **Purpose**: Cung cấp `run_episode`/`run_episodes` và orchestration của Random baseline trên nhiều environment.
- **Overview Pipeline**: `SeedSchedule` + `Policy` → `run_episodes` → `tuple[EpisodeResult]` → `run_random_baseline` → `BaselineResult`.
- **Detailed Plan**: Trách nhiệm; file; episode contract; validation; baseline; lỗi.
- **References**: [`episode_runner.py`](episode_runner.py), [`random_baseline.py`](random_baseline.py), [`contracts.py`](../contracts.py).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Điều phối tương tác Agent–Environment. Không định nghĩa solver, không vẽ hình. Phụ thuộc `environments`, `agents`, `evaluation/metrics` và `config`.

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`episode_runner.py`](episode_runner.py) | Vòng đời episode và chuỗi episode |
| [`random_baseline.py`](random_baseline.py) | Baseline Random trên mọi env cấu hình, kèm metadata |

## 3. episode_runner.py

### `run_episode(env, policy, seeds, episode_index, transition_sink=None) -> EpisodeResult`

Luồng:

1. Validate `episode_index` không âm và `EpisodeSeeds` không âm.
2. Lấy `policy_id`; ghi nhận `fallback_steps` ban đầu nếu policy có.
3. `env.reset(seed=reset_seed)`, snapshot observation; tạo RNG từ `action_seed`.
4. Lặp đến `terminated or truncated`:
   - Truyền observation snapshot read-only cho policy.
   - Action phải là `int` hợp lệ trong action space.
   - Kiểm tra instrumentation `fallback_steps`: không đổi kiểu giữa chừng, tăng 0 hoặc 1 mỗi quyết định.
   - `env.step(action)`; kiểm tra cờ boolean, reward hữu hạn, return hữu hạn.
   - Nếu có `transition_sink`, phát `RawTransition` gồm observation trước/sau, action, reward, cờ, seeds.
5. Trả `EpisodeResult` với return, length, cờ, fallback chênh lệch.

### `run_episodes(env_id, policy, environment_config, seeds, transition_sink=None) -> tuple[EpisodeResult, ...]`

- Kiểm tra `seeds.environment_id == env_id`, `seeds.policy_id == policy.policy_id`, stream name không rỗng, có ít nhất một episode.
- Tạo environment một lần, chạy episode theo thứ tự, luôn `env.close()` trong `finally`.

### Helper

- `_validate_seeds`, `_policy_id`, `_fallback_count`, `_observation_snapshot` (mảng 1 chiều số, hữu hạn).

## 4. random_baseline.py

### `run_random_baseline(environment_config, config) -> BaselineResult`

1. Tạo configuration payload và fingerprint SHA-256.
2. Lấy runtime report và environment infos.
3. Mỗi env: tạo Random policy, seed schedule riêng (`SeedSequence([master_seed, stable_id(stream), stable_id(env_id)])`), chạy `run_episodes`.
4. Gom episode theo env, tính `EpisodeSummary` và rolling mean.
5. Trả `BaselineResult` gồm episodes, summaries, rolling means, config fingerprint, `RunMetadata`.

### Helper

- `_stable_identifier(value)`: 4 byte đầu SHA-256.
- `_make_seed_schedule(environment_config, baseline_config, env_id)`: cặp `(reset_seed, action_seed)`.
- `_configuration_payload(...)`: chuỗi hóa cấu hình environment và baseline.
- `_fingerprint(configuration)`: SHA-256 của JSON sort keys.

## 5. Kiểu dữ liệu liên quan

`EpisodeSeeds`, `SeedSchedule`, `EpisodeResult`, `RawTransition`, `TransitionSink`, `BaselineResult`, `RunMetadata` trong [`contracts.py`](../contracts.py). `BaselineConfig` (class trong contracts) được export qua [`config/baseline_config.py`](../../config/baseline_config.py).

## 6. Lỗi

| Tình huống | Kết quả |
|---|---|
| Seed âm hoặc không phải `int` | `ValueError` |
| Policy thiếu `policy_id` | `ValueError` |
| Action không phải `int` hoặc ngoài action space | `ValueError` |
| Reward/return không hữu hạn | `ValueError` |
| Cờ termination không boolean | `ValueError` |
| Seed schedule lệch env/policy | `ValueError` |
| `fallback_steps` tăng không hợp lệ | `ValueError` |

## 7. Ghi chú

Baseline Random không học qua các episode; đây là policy đều cố định dùng làm mốc so sánh và nguồn mẫu cho sampling.
