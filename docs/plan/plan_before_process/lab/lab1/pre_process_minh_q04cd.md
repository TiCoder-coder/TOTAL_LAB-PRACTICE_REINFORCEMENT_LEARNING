# LAB 1 — PRE-PROCESS PLAN FOR MINH Q04C/D

## THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `pre_process_minh_q04cd.md` |
| Document ID | `RL-LAB1-Q04CD-MINH-PREPROCESS` |
| Trạng thái | `[STATUS: IMPLEMENTED — REVIEW PENDING]` |
| Người phụ trách | Minh (M04) |
| Ngày tạo | `2026-12-10T12:00:00+07:00` |
| Cập nhật lần cuối | `2026-12-10T12:00:00+07:00` |
| Mốc nhánh | `lab1.v3` tại `25f5573` |
| Kế hoạch chi tiết liên quan | [Kế hoạch chi tiết Q04C/D](../../../plan_detail/lab/lab1/plan_detail_minh_q04cd.md) |
| Phê duyệt | `OWNER_APPROVED` (2026-12-10): DPConfig proposed values, test creation allowed, `metrics.py` edit allowed, notebook N06–N10 allowed |

## 1. HIỆN TRẠNG CƠ SỞ

Đã kiểm tra trên nhánh `lab1.v3` (`25f5573`):

| Hạng mục | Bằng chứng |
|---|---|
| H01 Environment foundation | `environment_config.py`, `factory.py`, `inspection.py` tồn tại; smoke chạy được cả CartPole-v1 và MountainCar-v0 |
| H02 Random baseline | `random_agent.py`, `episode_runner.py`, `random_baseline.py`, `metrics.py`; 100 episodes mỗi environment chạy thành công |
| H03 Discretization | `discretization_config.py`, `specification.py`, `discretization.py`; 3 unit tests PASSED |
| Q04C/D source | Chưa có `sampling.py`, `empirical_model.py`, `dynamic_programming/`, `dynamic_programming_config.py`, `dp_plots.py` |
| Notebook | N01–N05 đã có; N06–N10 chưa có |

## 2. MÔI TRƯỜNG RUNTIME

- `.venv` đã tạo tại repository root bằng Python 3.11.9 (máy không có Python 3.12 dùng được với pip và wheel Windows).
- Đã cài: `gymnasium 1.4.0`, `numpy 2.4.6`, `matplotlib 3.11.2`, `pytest 9.2.0`.
- Lệch so với `requirements.txt`: Python 3.12 so với 3.11.9, và `numpy 2.5.5` so với `2.4.6` vì `numpy 2.5.5` yêu cầu Python >= 3.12.
- Hệ quả: `get_runtime_report()` báo `version_mismatches=('numpy',)`. Đây là lệch môi trường local, không phải lỗi source.
- `requirements.txt` không được thay đổi trong task này.

## 3. CÁC FILE ĐỌC TRƯỚC KHI LÀM

- [Lab 1 master plan](../../../plan_overview/lab/lab1/plan_overview.md)
- [rule_code.md](../../../../rule_for_human&AI/rule_code/rule_code.md)
- [architecture_rule.md](../../../../rule_for_human&AI/architecture_rule/architecture_rule.md)
- [working_rule.md](../../../../rule_for_human&AI/working_rule_between_human&Agent/working_rule.md)
- [EnvironmentConfig](../../../../../src/lab/lab_1/config/environment_config.py)
- [DiscretizationConfig](../../../../../src/lab/lab_1/config/discretization_config.py)
- [Contracts](../../../../../src/lab/lab_1/src/contracts.py)
- [Discretization](../../../../../src/lab/lab_1/src/mdp/discretization.py)
- [Specification](../../../../../src/lab/lab_1/src/mdp/specification.py)
- [Episode runner](../../../../../src/lab/lab_1/src/experiments/episode_runner.py)
- [Random agent](../../../../../src/lab/lab_1/src/agents/random_agent.py)
- [Metrics](../../../../../src/lab/lab_1/src/evaluation/metrics.py)
- [Notebook Lab 1](../../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb)

## 4. DANH SÁCH FILE ĐƯỢC PHÉP GHI CHÍNH XÁC

Đề xuất, chờ phê duyệt:

```text
src/lab/lab_1/config/dynamic_programming_config.py
src/lab/lab_1/src/mdp/sampling.py
src/lab/lab_1/src/mdp/empirical_model.py
src/lab/lab_1/src/dynamic_programming/bellman.py
src/lab/lab_1/src/dynamic_programming/value_iteration.py
src/lab/lab_1/src/dynamic_programming/policy_iteration.py
src/lab/lab_1/src/visualization/dp_plots.py
src/lab/lab_1/src/contracts.py
src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb
```

Có điều kiện, cần phê duyệt riêng:

```text
src/lab/lab_1/src/evaluation/metrics.py
src/lab/lab_1/__tests__/test_dynamic_programming.py
```

Không được sửa bất kỳ file nào khác.

## 5. INVARIANT ĐƯỢC BẢO VỆ

- Behavior và public field của H01, H02, H03 giữ tương thích ngược.
- `discretizer` là encoder duy nhất; không có encoder trùng lặp.
- `terminated` và `truncated` giữ riêng biệt.
- Terminal sentinel $N$ tách khỏi ordinary states và unknown states.
- Không tạo probability giả cho unknown rows.
- Không có dense tensor $(N, A, N)$.
- VI và PI dùng cùng Bellman core, cùng model, cùng gamma.
- Không có unbounded loop.
- Không có comment, docstring giải thích, icon hay commented-out code trong source.
- Seed tường minh; timestamp không phải seed.
- Không git add, commit, push, stash hoặc reset.

## 6. CÁC THAO TÁC THEO THỨ TỰ

1. Bổ sung `TransitionRecord`, `SamplingResult`, `CoverageDiagnostics`, `EmpiricalMDP`, `ModelValidationReport`, `DPResult` vào `contracts.py`.
2. Tạo `DPConfig` trong `dynamic_programming_config.py` theo giá trị đã được owner phê duyệt.
3. Tạo `sampling.py`: seed stream `sampling`, chạy qua Episode Runner, encode, xử lý terminal/truncation, sample cap, coverage diagnostics.
4. Tạo `empirical_model.py`: sparse counts, probabilities, expected rewards, known mask, fingerprint, structural validation, held-out assessment.
5. Tạo `bellman.py`: `action_value`, `optimality_backup`, `policy_backup`, `greedy_policy_from_values`.
6. Tạo `value_iteration.py`: bounded sweeps, residual history, stop reason, final optimality residual.
7. Tạo `policy_iteration.py`: bounded policy evaluation, improvement, policy stability, evaluation budget status.
8. Tạo `dp_plots.py`: convergence và comparison figure từ result objects.
9. Thêm cell N06–N10 và markdown trả lời Q04C/D vào notebook.
10. Verification nếu được cho phép: import check, chạy sampling/model/VI/PI trên CartPole, so sánh VI và PI, chạy tests hiện có để kiểm tra regression.

## 7. VALIDATION STRATEGY

Upstream regression: chạy lại 3 unit tests hiện có của `test_discretization.py` và smoke lại H01, H02.
Current phase: import check, fixture toán học nhỏ, row sum, count conservation, VI/PI value equivalence.
Downstream compatibility: chưa có downstream M05 source; chỉ bảo đảm API result objects khớp contract trong master plan.

## 8. ĐIỀU KIỆN DỪNG

Dừng và báo cáo nếu:

- Owner chưa phê duyệt plan này hoặc bảng `DPConfig`.
- Upstream test hoặc smoke thất bại.
- Cần thay đổi shared contract ngoài định nghĩa đã duyệt.
- Cần sửa file ngoài write set.
- VI hoặc PI không hội tụ trong budget mà không giải thích được.
- Phát hiện lỗi mới ngoài scope Q04C/D.
- Không có quyền tạo hoặc chạy test mới.

## 9. TRẠNG THÁI CÁC GATE

```text
RELATED_FILE_READ_COMPLETE=true
WORKING_RULE_READ=true
ARCHITECTURE_RULE_READ=true
RULE_CODE_READ=true
PHASE_DETAIL_READ_COMPLETE=true
UPSTREAM_REQUIRED_PHASES_HEALTHY=true
UPSTREAM_EVIDENCE=pytest 3 passed; H01 smoke passed; H02 100+100 episodes passed
PREPROCESS_PLAN_CREATED=true
USER_APPROVED_PREPROCESS_PLAN=true
NO_OTHER_ACTIVE_EXECUTION_TASK=true
DP_CONFIG_FROZEN=true
EXECUTION_STATUS=IMPLEMENTED_PENDING_OWNER_REVIEW
```

## 10. CẦN OWNER QUYẾT ĐỊNH

1. Giá trị cuối cùng của `DPConfig` (gamma, tolerances, sampling checkpoints, hard cap, validation budget, solver iterations, wall-time cap).
2. Có được tạo và chạy test mới không, và đặt test ở đâu.
3. Có được chỉnh `evaluation/metrics.py` (file của Nhật) cho `compare_planning_results` không.
4. Có được thêm cell N06–N10 vào notebook chung trong cùng task này không.
5. Phê duyệt plan này để bắt đầu implementation hay chưa.
