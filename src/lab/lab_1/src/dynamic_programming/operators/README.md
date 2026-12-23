# Dynamic Programming · Operators

- **Motivation/Background**: Toán tử Bellman là lõi toán học của planning. Trước đây chúng nằm lẫn trong `bellman.py`; nay được tách thành các hàm thuần, không side effect, để solver loop và phần đo lường không phải trộn với công thức.
- **Purpose**: Cung cấp kỳ vọng successor, giá trị hành động và các toán tử backup (optimality, policy, greedy extraction, residual).
- **Overview Pipeline**: `EmpiricalMDP` + `V` → `edge_rows()` → `successor_expectations()` → `action_values()` → `optimality_backup()` / `policy_backup()` / `greedy_policy_from_values()` / `optimality_residual()`.
- **Detailed Plan**: Trách nhiệm từng file; định nghĩa toán tử; quy ước `-inf`; invariant số học.
- **References**: [Dynamic Programming](../README.md), [Contracts](../../contracts/README.md), [tests](./__tests__/README.md).
- **Created**: 2026-12-23T10:04:00+07:00
- **Last Updated**: 2026-12-23T10:04:00+07:00

---

<div align="center"><strong>∑ SUCCESSOR EXPECTATION · Q-VALUES · BELLMAN BACKUPS</strong></div>

## 1. Kiến trúc

```text
dynamic_programming/operators/
├─ __init__.py   # re-export toàn bộ toán tử
├─ expectations.py # edge_rows, successor_expectations
├─ q_values.py     # action_value, action_values
└─ backups.py      # optimality_backup, policy_backup, greedy_policy_from_values, optimality_residual
```

`bellman.py` ở cấp trên là facade tương thích ngược re-export các tên cũ.

## 2. Định nghĩa toán học

Mô hình thưa CSR trên `(s, a)`; `row = s * num_actions + a`.

\[
\mathbb{E}[V](s,a) = \sum_{s'} P(s' \mid s,a)\, V(s'), \qquad Q(s,a) = R(s,a) + \gamma\, \mathbb{E}[V](s,a)
\]

\[
(TV)(s) = \max_a Q(s,a), \qquad (T_\pi V)(s) = Q(s, \pi(s)), \qquad \mathrm{residual} = \lVert TV - V \rVert_\infty
\]

## 3. Từng file

### `expectations.py`

| Hàm | Vai trò |
|---|---|
| `edge_rows(model)` | Lặp row index theo số edge (`np.diff(row_offsets)`) để có một nhãn row cho mỗi edge. |
| `successor_expectations(model, values, rows)` | `bincount(rows, weights=P * V[successor])` rồi reshape `(num_states, num_actions)`. |

### `q_values.py`

| Hàm | Vai trò |
|---|---|
| `action_value(model, values, state, action, gamma)` | `Q` cho một cặp; raise `ValueError` nếu ngoài range hoặc cặp chưa từng được thăm. |
| `action_values(model, values, gamma)` | Bảng Q đầy đủ; cặp chưa biết nhận `-inf`. |

### `backups.py`

| Hàm | Vai trò |
|---|---|
| `optimality_backup(model, values, gamma)` | `T*V`; mảng `num_states + 1`; state không hỗ trợ và terminal giữ `0`. |
| `policy_backup(model, values, policy, gamma)` | `T_pi V`; action policy `-1` (terminal / chưa định nghĩa) giữ `0`. |
| `greedy_policy_from_values(model, values, gamma)` | `argmax_a Q`, `-1` cho state không có action hữu hạn nào; mảng `num_states + 1`. |
| `optimality_residual(model, values, gamma)` | `||T*V - V||_inf`; bằng 0 đúng khi `V` tối ưu. |

## 4. Invariant

1. Không hàm nào mutate `model` hay `values` đầu vào.
2. `V` phải có `num_states + 1` phần tử (phần tử cuối là value terminal = 0).
3. Cặp chưa thăm: `Q = -inf`, không nằm trong `max`, policy `-1`.
4. `residual >= 0`, và `residual == 0` tương đương chính xác với điểm bất động của `T*`.

**Liên kết:** [Dynamic Programming](../README.md) · [Lab root](../../../README.md) · [tests](./__tests__/README.md).
