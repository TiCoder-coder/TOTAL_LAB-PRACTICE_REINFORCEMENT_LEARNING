"""Shared planning instrumentation (wall clock, CPU time, peak memory)."""

from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass
class PlanningMeasurement:
    """Đo wall time, CPU time và bộ nhớ đỉnh của một lần chạy solver.

    Args:
        PlanningMeasurement.started: float — mốc perf_counter lúc vào khối with.
        PlanningMeasurement.cpu_started: float — mốc process_time lúc vào khối with.
        PlanningMeasurement.peak_memory_bytes: int = 0 — điền khi thoát khối with.

    Workflow:
        1. measure_planning() ghi hai mốc thời gian, gọi tracemalloc.start(),
           tạo PlanningMeasurement rồi yield cho thân `with`.
        2. Trong lúc chạy Value Iteration hoặc Policy Iteration, hai property
           wall_time_seconds và cpu_time_seconds tính hiệu số với mốc bắt đầu để
           kiểm soát deadline.
        3. Khi thoát khối (kể cả có exception), finally đọc
           tracemalloc.get_traced_memory()[1], dừng tracemalloc và gán kết quả
           vào peak_memory_bytes — vì vậy phải đọc field này sau `with`.

    Returns:
        PlanningMeasurement — wall_time_seconds: float, cpu_time_seconds: float,
            peak_memory_bytes: int; các giá trị này được copy vào DPResult.
    """

    started: float
    cpu_started: float
    peak_memory_bytes: int = 0

    @property
    def wall_time_seconds(self) -> float:
        return time.perf_counter() - self.started

    @property
    def cpu_time_seconds(self) -> float:
        return time.process_time() - self.cpu_started


@contextmanager
def measure_planning() -> Iterator[PlanningMeasurement]:
    """Context manager đo wall time, CPU time và bộ nhớ đỉnh cho một lần chạy planning.

    Args:
        Không có tham số đầu vào.

    Workflow:
        1. Ghi perf_counter() và process_time() làm hai mốc bắt đầu.
        2. Gọi tracemalloc.start() rồi yield một PlanningMeasurement mới.
        3. Trong khối with, solver đọc wall_time_seconds/cpu_time_seconds để
           kiểm tra deadline của Value Iteration hoặc Policy Iteration.
        4. Trong finally, đọc tracemalloc.get_traced_memory()[1], gán vào
           peak_memory_bytes, gọi tracemalloc.stop(), rồi kết thúc context.

    Returns:
        Iterator[PlanningMeasurement] — object đo đạc dùng sau khi thoát with.
    """
    started = time.perf_counter()
    cpu_started = time.process_time()
    tracemalloc.start()
    measurement = PlanningMeasurement(started=started, cpu_started=cpu_started)
    try:
        yield measurement
    finally:
        _, peak_memory_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        measurement.peak_memory_bytes = int(peak_memory_bytes)
