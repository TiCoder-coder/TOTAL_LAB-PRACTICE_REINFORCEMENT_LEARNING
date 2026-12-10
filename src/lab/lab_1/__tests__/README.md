# Lab 1 Tests — Hướng dẫn kiểm tra chất lượng

- **Motivation/Background**: Lab 1 hiện tổ chức test tập trung dưới `__tests__/`, tách khỏi source/config; test source thể hiện các invariant mà implementation dự kiến giữ.
- **Purpose**: Ghi lại test inventory, scenario/expected invariants, command chạy và ranh giới evidence hiện có.
- **Overview Pipeline**: Chuẩn bị compatible Python/dependencies và pytest → chạy test modules tập trung từ repo root → đọc assertion/failure, không suy đoán test status từ source.
- **Detailed Plan**: Tổ chức; test cases discretization; test cases empirical model/DP; cách chạy; giới hạn và cách mở rộng.
- **References**: [main Lab report](../README.md), [source docs](../src/README.md), [configuration docs](../config/README.md), [test workflow rule](../../../../docs/rule_for_human%26AI/rule_for_agent_write_test_case/workflow%26rule_to_write%26run_test_case.md).
- **Created**: 2026-12-10T15:34:29+07:00
- **Last Updated**: 2026-12-10T15:49:15+07:00

---

<div align="center"><strong>✓ QUALITY ASSURANCE · INVARIANTS · EVIDENCE STATUS</strong></div>

## 1. Phạm vi và inventory

Hai test module hiện có ở Lab-level:

| File | Số test functions | Phạm vi |
|---|---:|---|
| [`test_discretization.py`](./test_discretization.py) | 3 | Config/spec, discretizer/indexing/clipping và plot report |
| [`test_dynamic_programming.py`](./test_dynamic_programming.py) | 5 | DP config, Bellman fixture, VI/PI, planning comparison, sampling/model diagnostics |

Framework được dùng là `pytest`; test files cũng dùng NumPy và cấu hình Matplotlib `Agg`. `pytest` không nằm trong [`requirements.txt`](../requirements.txt), nên cần có sẵn trong test environment. Test modules import package bằng `src.lab.lab_1...`; chạy từ repository root để import resolution đúng.

## 2. `test_discretization.py`

| Test case | Target module | Scenario | Expected invariant |
|---|---|---|---|
| `test_discretization_config_validation_and_fingerprint` | `config/discretization_config.py` | Hai default configs; zero bin; index order `F` | Fingerprints cùng config giống nhau; bins không hợp lệ và non-C index order raise `ValueError` |
| `test_cartpole_mdp_specification` | `environments/inspection.py`, `mdp/specification.py` | Inspect CartPole rồi mô tả MDP với γ=0.99 | ID CartPole, continuous state, 4 components, actions `(0,1)` |
| `test_discretizer_indexing_clipping_and_plots` | `mdp/discretization.py`, `visualization/discretization_plots.py` | Cardinality, flatten round-trip, encode, finite clipping, NaN/sai shape, plot | 10,000 states + sentinel; `(4,2,7,1)→4271`; clipping counts đúng; invalid observations raise `ValueError`; report có array size 10,001 và trả Figure |

## 3. `test_dynamic_programming.py`

| Test case | Target module | Scenario | Expected invariant |
|---|---|---|---|
| `test_dp_config_validation_and_fingerprint` | `config/dynamic_programming_config.py` | Defaults, γ=1, tolerance=0, checkpoint không tăng/vượt cap | Fingerprints ổn định; invalid values raise `ValueError` |
| `test_bellman_fixture_matches_hand_calculation` | `dynamic_programming/bellman.py` | Một state, hai actions, terminal/self-loop fixture, γ=0.9 | Action values/backup/residual khớp hand calculation; action vượt range bị từ chối |
| `test_value_and_policy_iteration_agree_on_fixture` | `dynamic_programming/value_iteration.py`, `policy_iteration.py` | Hai solver cùng fixture model với tight tolerances | Cả hai converge, value gần 10, chọn action 1, terminal policy là `-1` |
| `test_planning_comparison_requires_same_model` | `evaluation/metrics.py`, `visualization/dp_plots.py` | Compare solver results cùng fixture | Bảng comparison báo agreement/faster algorithm; plot trả Figure. Test hiện tại **không** tạo fingerprint mismatch để kiểm tra negative path dù tên test nhắc cùng model |
| `test_sampling_estimation_and_validation_on_cartpole` | `mdp/sampling.py`, `empirical_model.py` và CartPole runtime | Thu sample ngắn qua Gymnasium, estimate/validate model | Tôn trọng cap, fingerprint khớp, coverage có transitions/pairs/checkpoint, row sums/terminal index đúng, unknown rewards là NaN |

Trong test sampling, `assess_model_predictions(model, samples)` dùng chính `samples` đã dùng để fit model; đây không phải held-out predictive evaluation độc lập. Notebook N07 dùng một lần sampling thứ hai với seed stream `validation` riêng.

## 4. Cách chạy

Từ repository root, trong môi trường có dependency runtime và `pytest`:

```sh
python -m pytest src/lab/lab_1/__tests__/ -v
```

Chỉ chạy discretization tests:

```sh
python -m pytest src/lab/lab_1/__tests__/test_discretization.py -v
```

Chỉ chạy DP/model tests:

```sh
python -m pytest src/lab/lab_1/__tests__/test_dynamic_programming.py -v
```

Các command trên là hướng dẫn cho người phát triển; **không được chạy trong documentation task**. Trạng thái evidence: `NOT_RUN_IN_CURRENT_TASK`. Không có coverage report được cung cấp; không công bố coverage percentage hoặc “all tests passed”.

## 5. Mở rộng test suite

Thêm test dưới vị trí được governance phê duyệt, dùng deterministic fixture nhỏ cho Bellman/solver invariants, và ghi rõ test nào chạm Gymnasium environment thật. Tách riêng structural model validation với independent predictive evaluation. Với các nhánh chưa có test tương ứng (ví dụ config/test directories nested), ghi rõ thay vì suy diễn rằng đã được bao phủ.

**Tài liệu liên quan:** [source/API guide](../src/README.md) · [config guide](../config/README.md) · [config test directory](../config/__tests__/README.md) · [source test directory](../src/__tests__/README.md).
