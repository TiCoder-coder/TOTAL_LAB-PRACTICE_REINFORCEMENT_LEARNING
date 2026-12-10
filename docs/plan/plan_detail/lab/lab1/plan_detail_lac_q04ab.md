# LAB 1 — DETAIL PLAN FOR LẠC Q04A/B

## THÔNG TIN TÀI LIỆU

| Trường | Giá trị |
|---|---|
| Document | `plan_detail_lac_q04ab.md` |
| Document ID | `RL-LAB1-Q04AB-LAC-DETAIL` |
| Người phụ trách | Lạc (M03) |
| Ngày tạo | `2026-12-10T10:42:00+07:00` |
| Cập nhật lần cuối | `2026-12-10T10:42:00+07:00` |

## 1. MỤC TIÊU KỸ THUẬT

1. **T03.1 (`mdp/specification.py`)**: Mô hình hóa `CartPole-v1` thành MDP $(S, A, P, R, \gamma)$ từ `EnvironmentInfo` chuẩn của M01, phân biệt natural termination với external truncation.
2. **T03.2 (`config/discretization_config.py`)**: Đóng băng cấu hình mặc định:
   - `cart_position`: `[-2.4, 2.4]`, `10` bins
   - `cart_velocity`: `[-3.0, 3.0]`, `10` bins
   - `pole_angle`: `[-\pi/15, \pi/15]`, `10` bins
   - `pole_angular_velocity`: `[-3.5, 3.5]`, `10` bins
3. **T03.3 (`mdp/discretization.py`)**:
   - $N = n_0 \cdot n_1 \cdot n_2 \cdot n_3 = 10,000$ ordinary states (`[0, 9999]`), `terminal_index = N = 10,000`.
   - C-order flatten/unflatten: $\text{index} = (((b_0 n_1 + b_1) n_2 + b_2) n_3 + b_3)$, kiểm chứng `(4, 2, 7, 1) <-> 4271`.
   - Observation hữu hạn vượt biên được clip và ghi nhận `ClippingDiagnostics`; observation `NaN`/`Inf` hoặc sai shape raise `ValueError`.
4. **T03.4 (`visualization/discretization_plots.py`)**: Vẽ 2D projection `cart_position` vs `pole_angle`, bin edges theo 4 chiều, và so sánh số trạng thái $N = k^4$ với $k \in \{5, 10, 20\}$.

## 2. KẾ HOẠCH KIỂM THỬ

- Chạy `python -m pytest src/lab/lab_1/__tests__/test_discretization.py -v`:
  - `test_discretization_config_validation_and_fingerprint`
  - `test_cartpole_mdp_specification`
  - `test_discretizer_indexing_clipping_and_plots`
