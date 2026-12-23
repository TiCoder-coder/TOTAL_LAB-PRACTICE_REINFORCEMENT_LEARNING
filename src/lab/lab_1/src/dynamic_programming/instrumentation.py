"""Shared planning instrumentation (wall clock, CPU time, peak memory)."""

from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass
class PlanningMeasurement:
    """Resource measurements captured around a planning run."""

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
    """Measure wall time, CPU time and peak memory of a planning block.

    ``peak_memory_bytes`` is filled in when the block exits, so read it after
    the ``with`` statement rather than inside the block.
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
