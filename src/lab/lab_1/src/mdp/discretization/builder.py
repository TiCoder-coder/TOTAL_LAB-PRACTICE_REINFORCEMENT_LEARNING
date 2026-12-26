"""Construction and description of discretizers from configuration."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from ....config.discretization_config import DiscretizationConfig
from .spec import DiscretizationReport, DiscretizationSpec
from .state_discretizer import StateDiscretizer


def build_discretizer(config: DiscretizationConfig) -> StateDiscretizer:
    """Khởi tạo bộ rời rạc hóa StateDiscretizer và mã băm định danh từ DiscretizationConfig.

    Args:
        config: DiscretizationConfig — cấu hình đã validate gồm tên chiều, đơn vị, số bin
            và khoảng biên [low, high] cho 4 chiều trạng thái CartPole.

    Workflow:
        1. Sinh mảng bin edges bằng np.linspace(low, high, n_bins + 1) cho từng chiều và
           kiểm tra toàn bộ cạnh đều hữu hạn, tăng nghiêm ngặt.
        2. Tính tổng số trạng thái thường num_states = prod(config.bins) và gán
           terminal_index = num_states làm sentinel hấp thụ riêng.
        3. Serialize toàn bộ metadata lưới và danh sách edges bằng json.dumps(sort_keys=True),
           băm SHA-256 tạo fingerprint duy nhất chống lệch cấu hình giữa sampling/model/eval.
        4. Đóng gói DiscretizationSpec và khởi tạo StateDiscretizer.

    Returns:
        StateDiscretizer — bộ mã hóa/giải mã trạng thái rời rạc gắn kèm spec và fingerprint.
    """
    edges_list = []
    for (low, high), n_bins in zip(config.ranges, config.bins):
        dim_edges = np.linspace(low, high, n_bins + 1, dtype=np.float64)
        if not np.all(np.isfinite(dim_edges)) or np.any(np.diff(dim_edges) <= 0.0):
            raise ValueError("Generated bin edges must be finite and strictly increasing")
        edges_list.append(dim_edges)

    num_states = int(math.prod(config.bins))
    payload = json.dumps(
        {
            "dimension_names": config.dimension_names,
            "units": config.units,
            "bins": config.bins,
            "edges": [e.tolist() for e in edges_list],
            "index_order": config.index_order,
            "overflow_strategy": config.overflow_strategy,
            "schema_version": config.schema_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    fp = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    spec = DiscretizationSpec(
        dimension_names=config.dimension_names,
        units=config.units,
        bins=config.bins,
        edges=(edges_list[0], edges_list[1], edges_list[2], edges_list[3]),
        index_order=config.index_order,
        overflow_strategy=config.overflow_strategy,
        num_states=num_states,
        terminal_index=num_states,
        schema_version=config.schema_version,
        fingerprint=fp,
    )
    return StateDiscretizer(spec)


def describe_discretization(discretizer: StateDiscretizer) -> DiscretizationReport:
    """Tổng hợp báo cáo độ rộng bin và kích thước không gian trạng thái của bộ rời rạc hóa.

    Args:
        discretizer: StateDiscretizer — bộ rời rạc hóa đã khởi tạo từ build_discretizer().

    Workflow:
        1. Lấy DiscretizationSpec từ discretizer.
        2. Tính độ rộng mỗi bin (edges[1] - edges[0]) cho cả 4 chiều trạng thái.
        3. Lập bảng so sánh tăng trưởng số trạng thái N = b^4 tại các mốc b = 5, 10, 20.
        4. Đóng gói kết quả kèm kích thước mảng giá trị (num_states + 1) vào DiscretizationReport.

    Returns:
        DiscretizationReport — bản tóm tắt cấu hình lưới dùng cho bảng báo cáo và biểu đồ.
    """
    spec = discretizer.spec
    widths = tuple(float(e[1] - e[0]) for e in spec.edges)
    comparison = tuple((b, b**4) for b in (5, 10, 20))
    return DiscretizationReport(
        spec=spec,
        bin_widths=(widths[0], widths[1], widths[2], widths[3]),
        total_value_array_size=spec.num_states + 1,
        cardinality_comparison=comparison,
    )
