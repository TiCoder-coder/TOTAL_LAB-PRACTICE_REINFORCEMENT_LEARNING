"""Immutable data contracts describing a state discretization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiscretizationSpec:
    """Grid definition shared by the discretizer and downstream reports."""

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
    """How often observations fell outside the configured ranges."""

    total_observations: int
    clipped_per_dimension: tuple[int, int, int, int]
    clipping_rate_per_dimension: tuple[float, float, float, float]


@dataclass(frozen=True)
class DiscretizationReport:
    """Human-readable summary of a built discretizer."""

    spec: DiscretizationSpec
    bin_widths: tuple[float, float, float, float]
    total_value_array_size: int
    cardinality_comparison: tuple[tuple[int, int], ...]
