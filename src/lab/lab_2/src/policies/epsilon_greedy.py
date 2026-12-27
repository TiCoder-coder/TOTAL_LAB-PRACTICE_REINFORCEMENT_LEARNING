"""Q-table setup, epsilon-greedy action selection and epsilon decay."""

from __future__ import annotations

from math import isfinite
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class SupportsRandom(Protocol):
    def random(self) -> float: ...

    def randint(self, low: int, high: int) -> int: ...

    def choice(self, values: NDArray[np.int64]) -> int: ...


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _index(name: str, value: object, bound: int | None = None) -> int:
    if type(value) is not int or value < 0 or (bound is not None and value >= bound):
        raise ValueError(f"{name} is outside its valid index range")
    return value


def init_q(n_states: int, n_actions: int) -> NDArray[np.float64]:
    """Khởi tạo Q-table mới toàn số 0 theo kích thước S × A.

    Args:
        n_states: int — số state lấy từ EnvironmentInfo.n_states.
        n_actions: int — số action lấy từ EnvironmentInfo.n_actions.

    Workflow:
        1. Kiểm tra n_states và n_actions đều là số nguyên dương, từ chối bool.
        2. Cấp phát mảng float64 shape (n_states, n_actions) với np.zeros, tạo
           object độc lập cho mỗi lần gọi để thay đổi ở lượt này không ảnh hưởng
           lượt khác.
        3. Trả Q-table chưa học, mọi phần tử bằng 0.0.

    Returns:
        NDArray[np.float64] — Q-table shape (n_states, n_actions), toàn 0.
    """
    _index("n_states", n_states)
    _index("n_actions", n_actions)
    if n_states == 0 or n_actions == 0:
        raise ValueError("n_states and n_actions must be positive")
    return np.zeros((n_states, n_actions), dtype=np.float64)


def choose_action(
    q: NDArray[np.float64],
    state: int,
    epsilon: float,
    rng: SupportsRandom,
) -> int:
    """Chọn action theo ε-greedy với uniform_max khi hòa điểm.

    Args:
        q: NDArray[np.float64] — Q-table shape (n_states, n_actions).
        state: int — chỉ số state hợp lệ trong [0, n_states).
        epsilon: float — xác suất khám phá hữu hạn trong [0, 1].
        rng: SupportsRandom — RNG do bên gọi cấp, có random() và randint() hoặc
            choice(); policy không dùng RNG toàn cục.

    Workflow:
        1. Kiểm tra q là mảng 2 chiều, n_states > 0, n_actions > 0, hàng q[state]
           toàn giá trị hữu hạn; kiểm tra state thuộc [0, n_states); kiểm tra
           epsilon hữu hạn trong [0, 1]. Sai thì raise ValueError.
        2. Rút u = rng.random(). Nếu u < epsilon thì rút đều trên toàn bộ action
           bằng rng.randint(0, n_actions), kể cả action đang đạt max.
        3. Ngược lại tìm G = các chỉ số đạt q[state].max(); bốc đều trong G bằng
           rng.choice(G) (hoặc rng.randint(0, len(G)) rồi ánh xạ về chỉ số action
           thật), bảo đảm tie-break uniform_max.
        4. Trả chỉ số int, không chỉnh sửa mảng q.

    Returns:
        int — action được chọn trong [0, n_actions).
    """
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("q must be a nonempty 2D array")
    n_states, n_actions = arr.shape
    _index("state", state, n_states)
    eps = _finite_number("epsilon", epsilon)
    if not 0.0 <= eps <= 1.0:
        raise ValueError("epsilon outside valid range [0, 1]")
    row = arr[state]
    if not np.isfinite(row).all():
        raise ValueError("q row must be finite")
    u = rng.random()
    if u < eps:
        return int(rng.randint(0, n_actions))
    best = float(row.max())
    candidates = np.flatnonzero(row == best).astype(np.int64)
    if hasattr(rng, "choice"):
        return int(rng.choice(candidates))
    return int(candidates[int(rng.randint(0, candidates.size))])


def next_epsilon(epsilon: float, decay: float, floor: float) -> float:
    """Tính epsilon cho episode kế tiếp theo lịch decay có sàn.

    Args:
        epsilon: float — epsilon hiện tại, hữu hạn trong [0, 1].
        decay: float — hệ số nhân hữu hạn trong (0, 1].
        floor: float — sàn epsilon hữu hạn trong [0, epsilon].

    Workflow:
        1. Kiểm tra epsilon, decay, floor đều là số thực hữu hạn không phải bool.
        2. Từ chối epsilon ngoài [0, 1], decay <= 0 hoặc decay > 1, floor ngoài
           [0, epsilon]; decay = 1 được chấp nhận và giữ nguyên epsilon.
        3. Tính max(floor, epsilon * decay) và trả float.

    Returns:
        float — epsilon ở episode sau, không nhỏ hơn floor.
    """
    eps = _finite_number("epsilon", epsilon)
    d = _finite_number("decay", decay)
    low = _finite_number("floor", floor)
    if not 0.0 <= eps <= 1.0:
        raise ValueError("epsilon outside valid range [0, 1]")
    if d <= 0.0 or d > 1.0:
        raise ValueError("decay outside valid range (0, 1]")
    if not 0.0 <= low <= eps:
        raise ValueError("floor outside valid range [0, epsilon]")
    return max(low, eps * d)
