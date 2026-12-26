"""Immutable data contracts describing a state discretization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiscretizationSpec:
    """Hợp đồng dữ liệu bất biến mô tả cấu trúc lưới rời rạc hóa dùng chung cho toàn pipeline.

    Args:
        dimension_names: tuple[str, str, str, str] — tên 4 chiều trạng thái.
        units: tuple[str, str, str, str] — đơn vị đo tương ứng từng chiều.
        bins: tuple[int, int, int, int] — số lượng bin mỗi chiều.
        edges: tuple[np.ndarray, ...] — 4 mảng ranh giới bin (mỗi mảng dài n_bins + 1).
        index_order: str — quy ước đánh chỉ số phẳng ("C").
        overflow_strategy: str — chiến lược xử lý observation vượt biên.
        num_states: int — tổng số trạng thái thường N = prod(bins).
        terminal_index: int — chỉ số trạng thái terminal hấp thụ (= N).
        schema_version: str — phiên bản schema của đặc tả lưới.
        fingerprint: str — mã băm SHA-256 định danh duy nhất cấu hình lưới.

    Workflow:
        1. Lưu toàn bộ đặc tả lưới bất biến để chia sẻ giữa StateDiscretizer, sampler, model và evaluator.

    Returns:
        DiscretizationSpec — đặc tả lưới chuẩn cho M03/M04.
    """

    dimension_names: tuple[str, str, str, str]
    units: tuple[str, str, str, str]
    bins: tuple[int, int, int, int]
    edges: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    index_order: str
    overflow_strategy: str
    num_states: int
    terminal_index: int
    schema_version: str
    fingerprint: str


@dataclass(frozen=True)
class ClippingDiagnostics:
    """Thống kê tần suất observation bị cắt biên (clip) trong quá trình mã hóa trạng thái.

    Args:
        total_observations: int — tổng số observation đã gọi encode() / encode_tuple().
        clipped_per_dimension: tuple[int, int, int, int] — số lần vượt biên theo từng chiều.
        clipping_rate_per_dimension: tuple[float, float, float, float] — tỷ lệ vượt biên từng chiều.

    Workflow:
        1. Lưu ảnh chụp thống kê clipping trả về bởi StateDiscretizer.get_clipping_diagnostics().

    Returns:
        ClippingDiagnostics — bản ghi chẩn đoán độ tràn biên của lưới rời rạc hóa.
    """

    total_observations: int
    clipped_per_dimension: tuple[int, int, int, int]
    clipping_rate_per_dimension: tuple[float, float, float, float]


@dataclass(frozen=True)
class DiscretizationReport:
    """Bản tóm tắt dễ đọc về độ mịn bin và độ lớn không gian trạng thái sau rời rạc hóa.

    Args:
        spec: DiscretizationSpec — đặc tả lưới gốc.
        bin_widths: tuple[float, float, float, float] — độ rộng mỗi bin theo từng chiều.
        total_value_array_size: int — kích thước mảng V(s) (= num_states + 1 gồm terminal).
        cardinality_comparison: tuple[tuple[int, int], ...] — bảng so sánh (số bin, b^4).

    Workflow:
        1. Tập hợp các chỉ số mô tả lưới để truyền cho renderer bảng và hàm vẽ biểu đồ.

    Returns:
        DiscretizationReport — đối tượng báo cáo cho mục Q04B / N05.
    """

    spec: DiscretizationSpec
    bin_widths: tuple[float, float, float, float]
    total_value_array_size: int
    cardinality_comparison: tuple[tuple[int, int], ...]
