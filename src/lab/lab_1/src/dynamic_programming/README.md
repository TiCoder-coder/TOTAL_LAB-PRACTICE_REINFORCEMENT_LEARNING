# dynamic_programming/ — Bellman core và các solver

- **Motivation/Background**: Value Iteration và Policy Iteration chia sẻ cùng các phép backup Bellman trên empirical MDP sparse. Tách phần lõi (`bellman.py`) khỏi hai vòng lặp thuật toán tránh lặp code và đảm bảo hai solver dùng chung đúng một định nghĩa `Q(s,a)`.
- **Purpose**: Cung cấp backup toán tử, greedy improvement, residual đo hội tụ, và hai solver trả về `DPResult` có diagnostics.
- **Overview Pipeline**: `EmpiricalMDP` → `bellman` primitives → `value_iteration` / `policy_iteration` → `DPResult`.
- **Detailed Plan**: Trách nhiệm; file; công thức; từng solver; stop reason; độ phức tạp; lỗi.
- **References**: [`bellman.py`](bellman.py), [`value_iteration.py`](value_iteration.py), [`policy_iteration.py`](policy_iteration.py), [`contracts.py`](../contracts.py), [`dynamic_programming_config.py`](../../config/dynamic_programming_config.py).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Chỉ phụ thuộc `EmpiricalMDP`, `DPConfig`, `contracts`, NumPy và `mdp/empirical_model.validate_empirical_mdp`. Không import evaluation, visualization hay notebook.

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`bellman.py`](bellman.py) | Backup toán tử và helper dùng chung |
| [`value_iteration.py`](value_iteration.py) | Bellman optimality sweeps |
| [`policy_iteration.py`](policy_iteration.py) | Policy evaluation + improvement lặp |

## 3. Toán học

Với tập action đã biết `A_known(s)` trên empirical model `(P̂, R̂)`:

$$Q_V(s,a)=\hat R(s,a)+\gamma\sum_{s'}\hat P(s'\mid s,a)V(s')$$

$$V_{k+1}(s)=\max_{a\in A_{known}(s)}Q_{V_k}(s,a)\qquad\text{(VI backup)}$$

$$V^{\pi}_{k+1}(s)=\hat R(s,\pi(s))+\gamma\sum_{s'}\hat P(s'\mid s,\pi(s))V^{\pi}_k(s')\qquad\text{(policy evaluation)}$$

Unknown ordinary state và terminal sentinel nhận boundary value `0`; unknown action bị mask khỏi `max`.

## 4. bellman.py

| Hàm | Input | Output | Việc làm |
|---|---|---|---|
| `_edge_rows(model)` | model | mảng row id mỗi edge | Lặp row index theo `diff(row_offsets)` |
| `_successor_expectations(model, values, edge_rows)` | model, values | ma trận `(S, A)` | `bincount` của `probabilities * values[successors]` |
| `action_value(model, values, state, action, gamma)` | chỉ số cụ thể | `float` | `Q` cho một cặp, raise nếu action chưa biết |
| `action_values(model, values, gamma)` | model, values | ma trận `Q` | `-inf` cho pair chưa biết |
| `optimality_backup(model, values, gamma)` | model, values | vector `S+1` | `max_a Q`, `0` cho state không hỗ trợ và terminal |
| `policy_backup(model, values, policy, gamma)` | model, values, policy | vector `S+1` | Backup theo policy, `-1` là state không hỗ trợ |
| `greedy_policy_from_values(model, values, gamma)` | model, values | policy `S+1` | `argmax Q`, `-1` khi không có action hữu hạn |
| `optimality_residual(model, values, gamma)` | model, values | `float` | `max |backup - values|` |

## 5. value_iteration.py

`value_iteration(model, config) -> DPResult`

1. Validate model; raise `ValueError` nếu không hợp lệ.
2. Đo wall time, CPU time, bộ nhớ đỉnh bằng `tracemalloc`.
3. Khởi tạo `values = 0`.
4. Mỗi sweep: `backup = optimality_backup(...)`, tính `delta = max|backup - values|`, cập nhật giá trị.
   - `delta <= vi_tolerance` → dừng `TOLERANCE_REACHED`.
   - Vượt `planning_wall_time_cap_seconds` → dừng `WALL_TIME_CAP`.
   - Hết `vi_max_sweeps` → `MAX_SWEEPS_REACHED`.
5. Tính greedy policy và final optimality residual riêng.
6. `converged = final_optimality_residual <= optimality_residual_tolerance` (tách biệt với `stop_reason`).
7. Trả `DPResult` với counters (`backup_count`, `edge_evaluation_count`) và fingerprints.

## 6. policy_iteration.py

`policy_iteration(model, config) -> DPResult`

| Helper | Việc làm |
|---|---|
| `_initial_policy(model)` | Chọn action supported đầu tiên cho mỗi state, `-1` nếu không có |
| `_evaluate_policy(model, policy, config, deadline)` | Sweep `policy_backup` đến `pi_evaluation_tolerance`; trả `(values, sweeps, converged, reason)` |
| `_preserve_tied_actions(model, values, current, greedy, gamma, tolerance)` | Giữ action hiện tại nếu vẫn nằm trong tolerance của `Q` tốt nhất |
| `_policy_edge_count(model, policy)` | Đếm successor edge mà policy dùng |

Vòng lặp ngoài (mỗi vòng):

1. Đánh giá policy hiện tại (có budget inner sweeps và deadline).
2. Nếu evaluation không hội tụ: dừng với reason tương ứng.
3. Cải thiện greedy, giữ action hòa, đếm số thay đổi.
4. Tính optimality residual.
5. Nếu policy ổn định: `converged` chỉ khi residual đạt tolerance, reason `POLICY_STABLE` hoặc `POLICY_STABLE_RESIDUAL_UNMET`.
6. Các giới hạn: `MAX_OUTER_ITERATIONS_REACHED`, `WALL_TIME_CAP`.

## 7. Stop reason tổng hợp

```text
VI: TOLERANCE_REACHED | MAX_SWEEPS_REACHED | WALL_TIME_CAP
PI: POLICY_STABLE | POLICY_STABLE_RESIDUAL_UNMET | EVALUATION_CONVERGED | EVALUATION_BUDGET_EXHAUSTED
    | WALL_TIME_CAP | MAX_OUTER_ITERATIONS_REACHED
```

`converged` là đánh giá riêng dựa trên optimality residual cuối, không đồng nghĩa tự động với `stop_reason`.

## 8. Độ phức tạp

Với `S` ordinary state, `A` action, `E` successor edge đã lưu: một Bellman sweep tuyến tính theo sparse edges, xấp xỉ `O(SA + E)`. VI với `K` sweep là `O(K(SA + E))`. PI phụ thuộc tổng inner evaluation sweep và số vòng improvement. Đây là phân tích từ implementation; thời gian đo trong notebook là measurement riêng của một lần chạy.

## 9. Lỗi

| Tình huống | Kết quả |
|---|---|
| Model không hợp lệ | `ValueError` từ `validate_empirical_mdp` |
| `action_value` với state/action ngoài bounds hoặc chưa biết | `ValueError` |

## 10. Giới hạn

Hội tụ chỉ áp dụng cho empirical MDP đã cấu hình. Không chứng minh policy tối ưu cho CartPole simulator liên tục ban đầu.
