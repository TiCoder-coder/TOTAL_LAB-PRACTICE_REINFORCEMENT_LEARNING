# Contracts

- **Motivation/Background**: Ban đầu mọi kiểu dữ liệu dùng chung nằm trong một file `contracts.py` khổng lồ, khó đọc vì trộn seed, MDP, runtime, planning và evaluation. Thư mục này tách theo miền nghiệp vụ, nhưng vẫn re-export đủ tên cũ để `from ..contracts import X` chạy nguyên vẹn.
- **Purpose**: Định nghĩa một nguồn sự thật duy nhất cho dữ liệu truyền giữa các tầng: environment → sampling → planning → evaluation → visualization.
- **Overview Pipeline**: Environment/thu mẫu sinh `RawTransition` → `TransitionRecord`/`SamplingResult` → `EmpiricalMDP` → solver sinh `DPResult` → `EvaluationResult`/`ComparisonResult` → báo cáo kèm `RunMetadata`.
- **Detailed Plan**: Module theo miền; bảng kiểu dữ liệu; quy ước bất biến; quan hệ giữa các contract.
- **References**: [Lab root](../README.md), [source README](../src/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>◇ SINGLE SOURCE OF TRUTH FOR CROSS-LAYER DATA</strong></div>

## 1. Kiến trúc

```text
contracts/
├─ __init__.py     # re-export 29 tên công khai (__all__)
├─ common.py       # Observation, Policy protocol
├─ episode.py      # EpisodeSeeds, SeedSchedule, RawTransition, TransitionSink, EpisodeResult, EpisodeSummary
├─ mdp.py          # TransitionRecord, CoverageDiagnostics, SamplingResult, EmpiricalMDP, ModelValidationReport, ModelPredictionReport
├─ runtime.py      # RunMetadata, BaselineConfig, BaselineResult, RuntimeReport
├─ planning.py     # DPResult, PlanningComparison
├─ evaluation.py   # EvaluationResult, ComparisonResult
└─ environments.py # EnvironmentInfo
```

## 2. Từng file

### `common.py`

| Tên | Định nghĩa |
|---|---|
| `Observation` | `NDArray[np.floating]` — observation liên tục của môi trường. |
| `Policy` | Protocol có thuộc tính `policy_id` và `__call__(observation, rng) -> int`. Mọi agent (random, greedy…) implement protocol này. |

### `episode.py`

| Tên | Ý nghĩa |
|---|---|
| `EpisodeSeeds` | `reset_seed`, `action_seed` của một episode. |
| `SeedSchedule` | `environment_id`, `policy_id`, `stream_name`, danh sách seeds theo episode. |
| `RawTransition` | Một bước chưa rời rạc hóa: observation, action, reward, next_observation, terminated/truncated, seeds. |
| `TransitionSink` | Alias `Callable[[RawTransition], None]` cho callback thu dữ liệu. |
| `EpisodeResult` | Tổng kết một episode: return, length, terminated/truncated, `fallback_steps`. |
| `EpisodeSummary` | Thống kê phân bố return/length trên nhiều episode. |

### `mdp.py`

| Tên | Ý nghĩa |
|---|---|
| `TransitionRecord` | Transition đã rời rạc hóa (state/action/next_state index, reward, cờ, sample_id). |
| `CoverageDiagnostics` | Độ phủ dữ liệu: states/pairs/edges duy nhất, thống kê visits, clipping, checkpoint. |
| `SamplingResult` | `transitions` + `coverage` + `spec_fingerprint` + `environment_id` + `sample_cap` + `collection_cutoff` + `run_metadata`. |
| `EmpiricalMDP` | Mô hình CSR: `row_offsets`, `successor_indices`, `probabilities`, `transition_counts`, `visit_counts`, `expected_rewards`, `known_action_mask`, các fingerprint, `sampling_metadata`. |
| `ModelValidationReport` | `is_valid`, số row biết/chưa biết, sai số tổng xác suất, sai số bảo toàn đếm, `issues`. |
| `ModelPredictionReport` | Đo trên held-out: `covered_pairs`, `successor_support_rate`, `mean_assigned_probability`, `mean_reward_absolute_error`, `unsupported_observations`. |

### `runtime.py`

| Tên | Ý nghĩa |
|---|---|
| `RunMetadata` | Truy vết mọi run: `run_id`, `timestamp`, phiên bản Python/library, `configuration`, `configuration_fingerprint`, `seed_streams`, `environment_ids`, `execution_status`, `stop_reason`, `source_revision`. |
| `BaselineConfig` | Cấu hình random baseline (≥ 2 episode để tính độ lệch chuẩn mẫu). |
| `BaselineResult` | Episodes, summaries, rolling means, `config_fingerprint`. |
| `RuntimeReport` | Thông tin runtime môi trường (phiên bản, env ids…). |

### `planning.py`, `evaluation.py`, `environments.py`

| Tên | Ý nghĩa |
|---|---|
| `DPResult` | Kết quả solver: values, policy, số vòng lặp, residual, thời gian, `RunMetadata`… |
| `PlanningComparison` | So sánh VI và PI trên cùng model. |
| `EvaluationResult` | Đánh giá một policy: `policy_id`, `summary`, rollouts… |
| `ComparisonResult` | Tập `EvaluationResult` cùng bảng so sánh. |
| `EnvironmentInfo` | Mô tả môi trường Gymnasium: id, action space, observation space, components. |

## 3. Invariant và quy ước

1. **Frozen dataclass**: contract là bất biến; muốn thay đổi thì tạo bản mới (`dataclasses.replace`).
2. **Backward compatibility**: `__all__` của package giữ đủ 29 tên cũ; import theo đường dẫn cũ luôn hoạt động.
3. **Fingerprint là cầu nối**: `spec_fingerprint` (lưới rời rạc) và `model_fingerprint` (mô hình) được mang theo qua mọi artifact để phát hiện dữ liệu lệch pha.
4. **Không logic nghiệp vụ**: contract chỉ mô tả dữ liệu; mọi phép tính nằm ở tầng sử dụng.

**Liên kết:** [Lab root](../README.md) · [MDP](../src/mdp/README.md) · [tests](./__tests__/README.md).
