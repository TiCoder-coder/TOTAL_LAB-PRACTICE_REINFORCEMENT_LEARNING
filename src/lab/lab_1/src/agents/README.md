# agents/ — Policy cho Lab 1

- **Motivation/Background**: Episode runner và sampler cần một policy tuân theo cùng một protocol để có thể thay thế lẫn nhau (Random baseline, adapter DP, policy tương lai) mà không sửa vòng lặp.
- **Purpose**: Cung cấp policy mẫu `RandomPolicy` và factory tạo nó.
- **Overview Pipeline**: `action_count` → `RandomPolicy` → `__call__(observation, rng)` → action nguyên.
- **Detailed Plan**: Trách nhiệm; file; protocol; hành vi; validation; mở rộng.
- **References**: [`random_agent.py`](random_agent.py), [`contracts.py`](../contracts.py) (`Policy`, `Observation`).
- **Created**: 2026-12-23T08:51:00+07:00
- **Last Updated**: 2026-12-23T08:51:00+07:00

---

## 1. Trách nhiệm

Chứa implementation policy dùng lại được. Policy là callable nhận observation và NumPy `Generator`, trả về action `int`. Package này không sở hữu environment lifecycle và không chạy episode.

## 2. Danh sách file

| File | Vai trò |
|---|---|
| [`random_agent.py`](random_agent.py) | `RandomPolicy` và `make_random_policy` |

## 3. Policy protocol

Định nghĩa trong [`contracts.py`](../contracts.py):

```text
Policy(Protocol)
  policy_id: str
  __call__(observation: Observation, rng: Generator) -> int
```

`Observation` là `NDArray[np.floating[Any]]` (type alias, chỉ import dưới `TYPE_CHECKING`).

## 4. random_agent.py

### `RandomPolicy` (frozen dataclass)

| Field | Ý nghĩa |
|---|---|
| `action_count` | Số action rời rạc; phải là `int` dương |
| `policy_id` | Chuỗi định danh không rỗng, mặc định `"random"` |

- `__post_init__` kiểm tra `action_count` là `int` (không phải `bool`) và `> 0`, `policy_id` là chuỗi không rỗng.
- `__call__(observation, rng)`: bỏ qua observation (`del observation`) và trả `int(rng.integers(0, action_count))` — chọn đều.

### `make_random_policy(action_count, *, policy_id="random") -> Policy`

Factory trả về `RandomPolicy`; keyword-only `policy_id` cho phép đặt tên policy khác khi cần (ví dụ trong evaluation).

## 5. Validation

| Tình huống | Kết quả |
|---|---|
| `action_count` không phải `int` hoặc `<= 0` | `ValueError` |
| `policy_id` rỗng hoặc không phải chuỗi | `ValueError` |

## 6. Mở rộng

- Thêm policy mới (ví dụ epsilon-greedy, policy học được) trong package này, giữ đúng protocol `Policy`.
- Episode runner chỉ yêu cầu policy có `policy_id` không rỗng, trả action `int` hợp lệ trong action space, và (nếu có) thuộc tính `fallback_steps` không âm tăng tối đa 1 mỗi quyết định.
