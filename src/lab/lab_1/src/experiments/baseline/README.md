# Experiments · Baseline

- **Motivation/Background**: Random baseline là mốc so sánh cho mọi phương pháp về sau. Để mốc đó đáng tin, seed phải tất định, cấu hình ảnh hưởng kết quả phải được ghi lại và băm thành fingerprint.
- **Purpose**: Sinh seed schedule cho baseline, gom toàn bộ cấu hình ảnh hưởng kết quả, chạy random policy trên mọi env và tổng hợp thành `BaselineResult`.
- **Overview Pipeline**: `EnvironmentConfig` + `BaselineConfig` → `configuration_payload()` → `fingerprint()`; `make_seed_schedule()` → `run_episodes()` → `summarize_episodes()` / `rolling_mean()` → `BaselineResult` + `RunMetadata`.
- **Detailed Plan**: Trách nhiệm từng file; seed derivation; fingerprint; invariant.
- **References**: [Experiments package](../README.md), [Runner](../runner/README.md), [Metrics](../../evaluation/metrics/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>◷ DETERMINISTIC BASELINE · CONFIG FINGERPRINT</strong></div>

## 1. Kiến trúc

```text
experiments/baseline/
├─ __init__.py # re-export
├─ schedule.py # stable_identifier, make_seed_schedule
└─ runner.py   # configuration_payload, fingerprint, run_random_baseline
```

`experiments/random_baseline.py` là facade tương thích ngược.

## 2. Từng file

### `schedule.py`

- `stable_identifier(value)`: SHA-256 → 4 byte đầu → int 32-bit.
- `make_seed_schedule(environment_config, baseline_config, env_id)`:
  `SeedSequence([master_seed, id(stream), id(env_id)])` sinh `2 * episodes_per_environment` giá trị `uint32`, ghép đôi `(reset, action)`; trả `SeedSchedule` với `policy_id` từ config.

### `runner.py`

| Hàm | Vai trò |
|---|---|
| `configuration_payload(environment_config, baseline_config)` | Dict toàn bộ cấu hình ảnh hưởng kết quả: env ids, render mode, master seed, max steps, env kwargs, versions, các tham số baseline. |
| `fingerprint(configuration)` | JSON sort key + SHA-256 hex. |
| `run_random_baseline(environment_config, config)` | Với từng env: tạo `RandomPolicy(action_count)`, sinh schedule, chạy episode, gom seeds. Tổng hợp `summaries` và `rolling_means` theo env, dựng `RunMetadata` (`run_id = random-baseline-<fp[:16]>`, seed streams gộp phẳng) và trả `BaselineResult`. |

## 3. Invariant

1. Cùng cấu hình ⇒ cùng fingerprint ⇒ cùng seed schedule.
2. `BaselineResult.config_fingerprint == run_metadata.configuration_fingerprint`.
3. `summaries` và `rolling_means` có đúng key là `environment_config.env_ids`.
4. Số seed trong metadata bằng `2 * episodes_per_environment * số env`.

**Liên kết:** [Experiments package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
