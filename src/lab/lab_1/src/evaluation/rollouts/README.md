# Evaluation · Rollouts

- **Motivation/Background**: So sánh policy (random baseline vs. greedy từ VI/PI) chỉ có ý nghĩa nếu mọi policy được đánh giá trên cùng seed, cùng số episode và cùng cấu hình môi trường. Thư mục này chuẩn hóa "protocol" đó và băm nó thành fingerprint.
- **Purpose**: Sinh seed schedule tất định cho từng policy, băm seed/protocol, tạo metadata truy vết, kiểm tra `DPResult` hợp lệ và điều phối so sánh nhiều policy.
- **Overview Pipeline**: `EnvironmentConfig` + `EvaluationConfig` → `evaluation_seed_schedule()` → `seed_fingerprint()`; `model + vi + pi` → `protocol_fingerprint()` → `validate_dp_result()` → `compare_policies()` → `make_metadata()`.
- **Detailed Plan**: Trách nhiệm từng file; cấu trúc seed; fingerprint payload; invariant tái lập.
- **References**: [Evaluation package](../README.md), [Metrics](../metrics/README.md), [Contracts](../../contracts/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>↻ SEED PROTOCOL · FINGERPRINTS · POLICY COMPARISON</strong></div>

## 1. Kiến trúc

```text
evaluation/rollouts/
├─ __init__.py   # re-export API ổn định
├─ protocol.py   # stable_identifier, evaluation_seed_schedule, seed_fingerprint, protocol_fingerprint
├─ validation.py # validate_dp_result
├─ metadata.py   # make_metadata
└─ comparison.py # compare_policies
```

## 2. Từng file

### `protocol.py`

| Hàm | Vai trò |
|---|---|
| `stable_identifier(text)` | SHA-256 → 32-bit unsigned int; biến tên stream/env/policy thành thành phần seed ổn định. |
| `evaluation_seed_schedule(env_config, eval_config, policy_id)` | `SeedSequence([master_seed, id(seed_stream), id(env_id)])` sinh `reset_seed`; `SeedSequence([master_seed, id(action_seed_prefix), id(env_id), id(policy_id)])` sinh `action_seed`; trả `SeedSchedule` đủ `episodes_per_policy` phần tử. |
| `seed_fingerprint(schedule)` | Băm JSON `[(reset_seed, action_seed), ...]` → SHA-256 hex. Hai schedule giống seed ⇒ cùng hash. |
| `protocol_fingerprint(eval_config, env_config, model, vi_result, pi_result)` | Băm toàn bộ thứ định nghĩa protocol: config fingerprint, master seed, max steps, render mode, model/spec fingerprint, policy fingerprint của VI và PI. |

### `validation.py`

`validate_dp_result(result)` kiểm tra tính nhất quán của kết quả solver (shape values/policy, terminal sentinel, residual hữu hạn, metadata đầy đủ) trước khi dùng để đánh giá; raise `ValueError` nếu sai.

### `metadata.py`

`make_metadata(...)` dựng `RunMetadata` cho evaluation: run id, timestamp, phiên bản thư viện, cấu hình đã dùng, `configuration_fingerprint`, seed streams, env ids, `execution_status`.

### `comparison.py`

`compare_policies(...)`:
1. Validate các `DPResult`.
2. Sinh seed schedule riêng cho từng policy (cùng master seed, khác `policy_id`).
3. Rollout từng episode với policy tương ứng và ghi `EpisodeResult`.
4. Tổng hợp bằng metrics và trả `ComparisonResult` kèm protocol fingerprint.

## 3. Invariant

1. **Cùng seed cho mọi policy**: reset seed giống nhau giữa các policy; chỉ action seed phụ thuộc `policy_id`.
2. **Fingerprint tất định**: cùng cấu hình ⇒ cùng `seed_fingerprint` và `protocol_fingerprint`; đổi bất kỳ thành phần nào trong payload ⇒ đổi hash.
3. **Không dùng kết quả solver lỗi**: `validate_dp_result` chặn trước khi rollout.
4. **Episode count khớp config**: `len(schedule.episode_seeds) == episodes_per_policy`.

**Liên kết:** [Evaluation package](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
