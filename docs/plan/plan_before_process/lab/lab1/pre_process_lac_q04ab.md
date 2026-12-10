# LAB 1 — PRE-PROCESS PLAN FOR LẠC Q04A/B

## THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `pre_process_lac_q04ab.md` |
| Document ID | `RL-LAB1-Q04AB-LAC-PREPROCESS` |
| Trạng thái | `[STATUS: IMPLEMENTED — REVIEW PENDING]` |
| Người phụ trách | Lạc (M03) |
| Ngày tạo | `2026-12-10T10:42:00+07:00` |
| Cập nhật lần cuối | `2026-12-10T10:42:00+07:00` |
| Mốc nhánh | `lab1.v3` (tách từ `origin/lab1.v2` tại `8656f7e`) |
| Kế hoạch chi tiết liên quan | [Kế hoạch chi tiết Q04A/B](../../../plan_detail/lab/lab1/plan_detail_lac_q04ab.md) |

## 1. HIỆN TRẠNG CƠ SỞ

- Source H01 (Thường) và H02 (Viên) đã có trên nhánh `origin/lab1.v2` (`8656f7e`).
- Đã có `EnvironmentConfig`, `EnvironmentInfo`, `inspect_environment`, `contracts.py`, và các cell N01–N03 trong notebook.
- Phạm vi `lab1.v3` chỉ triển khai phần **M03 (Q04A/B)**: mô hình hóa MDP cho CartPole và State Discretization, làm tiền đề bàn giao H03 cho Minh (M04 — `lab1.v4`) và Nhật (M05 — `lab1.v5`).

## 2. CÁC FILE ĐỌC TRƯỚC KHI LÀM

- [Lab 1 master plan](../../../plan_overview/lab/lab1/plan_overview.md)
- [Q04A/B detail plan](../../../plan_detail/lab/lab1/plan_detail_lac_q04ab.md)
- [EnvironmentConfig](../../../../../src/lab/lab_1/config/environment_config.py)
- [Contracts](../../../../../src/lab/lab_1/src/contracts.py)
- [Environment inspection](../../../../../src/lab/lab_1/src/environments/inspection.py)
- [Lab 1 notebook](../../../../../src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb)

## 3. DANH SÁCH FILE ĐƯỢC PHÉP GHI CHÍNH XÁC

```text
src/lab/lab_1/config/discretization_config.py
src/lab/lab_1/src/mdp/specification.py
src/lab/lab_1/src/mdp/discretization.py
src/lab/lab_1/src/visualization/discretization_plots.py
src/lab/lab_1/__tests__/test_discretization.py
src/lab/lab_1/notebook/lab1_reinforcement_learning_baseline.ipynb
```

## 4. CÁC THAO TÁC THEO THỨ TỰ

1. Tạo `DiscretizationConfig` với 4 chiều CartPole, kiểm tra bounds và SHA-256 `fingerprint()`.
2. Tạo `mdp/specification.py` (`describe_cartpole_mdp`) đọc trực tiếp từ `EnvironmentInfo`.
3. Tạo `mdp/discretization.py` (`StateDiscretizer`, `build_discretizer`, `describe_discretization`) với C-order `flatten`/`unflatten`, clipping diagnostics và từ chối observation nonfinite/sai shape.
4. Tạo `visualization/discretization_plots.py` (`plot_discretization`) minh họa 2D projection, bin edges và biểu đồ tăng trưởng $N = k^4$.
5. Viết unit tests tại `src/lab/lab_1/__tests__/test_discretization.py` và chạy `pytest`.
6. Bổ sung cell N04–N05 và trả lời Q04A/B vào notebook.
7. Bàn giao H03 cho Minh (`lab1.v4`).
