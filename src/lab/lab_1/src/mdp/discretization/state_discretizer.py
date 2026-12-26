"""Mapping continuous observations to integer state indices."""

from __future__ import annotations

import numpy as np

from .spec import ClippingDiagnostics, DiscretizationSpec


class StateDiscretizer:
    """Bộ mã hóa và giải mã observation 4 chiều liên tục sang chỉ số trạng thái rời rạc.

    Args:
        spec: DiscretizationSpec — đặc tả lưới gồm edges, bins, num_states, terminal_index và fingerprint.

    Workflow:
        1. Lưu biên thấp/cao từng chiều từ spec.edges và khởi tạo bộ đếm clipping.
        2. Hỗ trợ mã hóa observation thành tuple 4 chỉ số bin (encode_tuple) hoặc chỉ số phẳng
           C-order trong [0, num_states) (encode / encode_readonly).
        3. Cung cấp flatten() / unflatten() chuyển đổi hai chiều giữa tuple bin và state_index,
           cùng get_clipping_diagnostics() báo cáo tỷ lệ cắt biên.

    Returns:
        StateDiscretizer — thực thể rời rạc hóa trạng thái với terminal_index == num_states.
    """

    def __init__(self, spec: DiscretizationSpec) -> None:
        self._spec = spec
        self._lows = tuple(float(e[0]) for e in spec.edges)
        self._highs = tuple(float(e[-1]) for e in spec.edges)
        self._clipped_counts = [0, 0, 0, 0]
        self._total_encoded = 0

    @property
    def spec(self) -> DiscretizationSpec:
        return self._spec

    @property
    def num_states(self) -> int:
        return self._spec.num_states

    @property
    def terminal_index(self) -> int:
        return self._spec.terminal_index

    @property
    def fingerprint(self) -> str:
        return self._spec.fingerprint

    def _validate_observation(self, observation: np.ndarray) -> np.ndarray:
        arr = np.asarray(observation, dtype=np.float64)
        if arr.shape != (4,):
            raise ValueError(f"Expected observation shape (4,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation must contain only finite values")
        return arr

    def _bin_indices(self, arr: np.ndarray, clip_counts: list[int] | None) -> tuple[int, int, int, int]:
        indices: list[int] = []
        for dim in range(4):
            val = float(arr[dim])
            low = self._lows[dim]
            high = self._highs[dim]
            if val < low:
                if clip_counts is not None:
                    clip_counts[dim] += 1
                val = low
            elif val > high:
                if clip_counts is not None:
                    clip_counts[dim] += 1
                val = high

            edges = self._spec.edges[dim]
            n_bins = self._spec.bins[dim]
            if val == high:
                idx = n_bins - 1
            else:
                idx = int(np.searchsorted(edges, val, side="right")) - 1
                if idx < 0:
                    idx = 0
                elif idx >= n_bins:
                    idx = n_bins - 1
            indices.append(idx)
        return (indices[0], indices[1], indices[2], indices[3])

    def encode_readonly(self, observation: np.ndarray) -> int:
        """Mã hóa observation sang chỉ số trạng thái phẳng mà không cập nhật bộ đếm clipping.

        Args:
            observation: np.ndarray — vector trạng thái 4 chiều hữu hạn.

        Workflow:
            1. Chuyển observation sang mảng float64 và kiểm tra shape == (4,), toàn bộ hữu hạn.
            2. Tìm chỉ số bin cho từng chiều với clip_counts=None để không làm thay đổi trạng thái nội bộ.
            3. Nén tuple 4 chỉ số bin thành chỉ số phẳng C-order bằng flatten().

        Returns:
            int — chỉ số trạng thái thường trong [0, num_states).
        """
        arr = np.asarray(observation, dtype=np.float64)
        if arr.shape != (4,):
            raise ValueError(f"Expected observation shape (4,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation must contain only finite values")
        return self.flatten(self._bin_indices(arr, clip_counts=None))

    def encode_tuple(self, observation: np.ndarray) -> tuple[int, int, int, int]:
        """Mã hóa observation thành bộ 4 chỉ số bin và ghi nhận thống kê clipping.

        Args:
            observation: np.ndarray — vector trạng thái 4 chiều hữu hạn.

        Workflow:
            1. Kiểm tra shape (4,) và tính hữu hạn bằng _validate_observation().
            2. Tăng bộ đếm _total_encoded lên 1.
            3. Clip từng chiều vào [low, high], cập nhật _clipped_counts khi vượt biên,
               và tra chỉ số bin bằng np.searchsorted().

        Returns:
            tuple[int, int, int, int] — bộ 4 chỉ số bin hợp lệ ứng với 4 chiều trạng thái.
        """
        arr = self._validate_observation(observation)
        self._total_encoded += 1
        return self._bin_indices(arr, clip_counts=self._clipped_counts)

    def flatten(self, bin_indices: tuple[int, ...]) -> int:
        """Nén bộ 4 chỉ số bin thành một chỉ số trạng thái phẳng duy nhất theo C-order.

        Args:
            bin_indices: tuple[int, ...] — bộ 4 chỉ số bin (b0, b1, b2, b3).

        Workflow:
            1. Kiểm tra độ dài bằng 4 và từng chỉ số nằm trong [0, n_bins).
            2. Tích lũy theo công thức row-major: flat = flat * n_bins + idx.

        Returns:
            int — chỉ số trạng thái phẳng thuộc [0, num_states).
        """
        if len(bin_indices) != 4:
            raise ValueError("bin_indices must have length 4")
        flat = 0
        for idx, n_bins in zip(bin_indices, self._spec.bins):
            if idx < 0 or idx >= n_bins:
                raise ValueError("bin index out of bounds")
            flat = flat * n_bins + idx
        return flat

    def unflatten(self, state_index: int) -> tuple[int, int, int, int]:
        """Giải nén chỉ số trạng thái phẳng C-order về lại bộ 4 chỉ số bin (b0, b1, b2, b3).

        Args:
            state_index: int — chỉ số trạng thái thường nằm trong [0, num_states).

        Workflow:
            1. Kiểm tra state_index thuộc [0, num_states); ngoài biên thì raise ValueError.
            2. Lần lượt chia lấy dư và chia nguyên theo kích thước bin từ chiều cuối về chiều đầu.

        Returns:
            tuple[int, int, int, int] — bộ 4 chỉ số bin tương ứng với state_index.
        """
        if state_index < 0 or state_index >= self._spec.num_states:
            raise ValueError("state_index out of ordinary bounds")
        rem = state_index
        b3 = rem % self._spec.bins[3]
        rem //= self._spec.bins[3]
        b2 = rem % self._spec.bins[2]
        rem //= self._spec.bins[2]
        b1 = rem % self._spec.bins[1]
        b0 = rem // self._spec.bins[1]
        return (b0, b1, b2, b3)

    def encode(self, observation: np.ndarray) -> int:
        """Mã hóa observation 4 chiều thành chỉ số trạng thái phẳng có ghi nhận clipping.

        Args:
            observation: np.ndarray — vector trạng thái 4 chiều hữu hạn.

        Workflow:
            1. Gọi encode_tuple(observation) để lượng tử hóa và cập nhật bộ đếm clipping.
            2. Gọi flatten() để chuyển sang chỉ số nguyên duy nhất trong [0, num_states).

        Returns:
            int — chỉ số trạng thái phẳng thuộc [0, num_states).
        """
        return self.flatten(self.encode_tuple(observation))

    def get_clipping_diagnostics(self) -> ClippingDiagnostics:
        """Trả về ảnh chụp thống kê số lần và tỷ lệ clipping theo từng chiều trạng thái.

        Args:
            Không nhận tham số ngoài self.

        Workflow:
            1. Đọc tổng số lần mã hóa _total_encoded và danh sách _clipped_counts.
            2. Tính tỷ lệ clipping mỗi chiều (0.0 nếu chưa mã hóa mẫu nào).
            3. Đóng gói kết quả vào ClippingDiagnostics bất biến.

        Returns:
            ClippingDiagnostics — thống kê tổng quan về độ tràn biên trong quá trình encode.
        """
        total = self._total_encoded
        rates = tuple((c / total) if total > 0 else 0.0 for c in self._clipped_counts)
        return ClippingDiagnostics(
            total_observations=total,
            clipped_per_dimension=(
                self._clipped_counts[0],
                self._clipped_counts[1],
                self._clipped_counts[2],
                self._clipped_counts[3],
            ),
            clipping_rate_per_dimension=(rates[0], rates[1], rates[2], rates[3]),
        )
