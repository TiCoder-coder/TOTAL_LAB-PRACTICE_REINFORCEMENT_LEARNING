from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from ...config.discretization_config import DiscretizationConfig


@dataclass(frozen=True)
class DiscretizationSpec:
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
    total_observations: int
    clipped_per_dimension: tuple[int, int, int, int]
    clipping_rate_per_dimension: tuple[float, float, float, float]


@dataclass(frozen=True)
class DiscretizationReport:
    spec: DiscretizationSpec
    bin_widths: tuple[float, float, float, float]
    total_value_array_size: int
    cardinality_comparison: tuple[tuple[int, int], ...]


class StateDiscretizer:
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

    def encode_readonly(self, observation: np.ndarray) -> int:
        arr = np.asarray(observation, dtype=np.float64)
        if arr.shape != (4,):
            raise ValueError(f"Expected observation shape (4,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation must contain only finite values")
        indices: list[int] = []
        for dim in range(4):
            val = float(arr[dim])
            low = self._lows[dim]
            high = self._highs[dim]
            if val < low:
                val = low
            elif val > high:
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
        return self.flatten((indices[0], indices[1], indices[2], indices[3]))

    def encode_tuple(self, observation: np.ndarray) -> tuple[int, int, int, int]:
        arr = self._validate_observation(observation)
        self._total_encoded += 1
        indices: list[int] = []
        for dim in range(4):
            val = float(arr[dim])
            low = self._lows[dim]
            high = self._highs[dim]
            if val < low:
                self._clipped_counts[dim] += 1
                val = low
            elif val > high:
                self._clipped_counts[dim] += 1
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

    def flatten(self, bin_indices: tuple[int, ...]) -> int:
        if len(bin_indices) != 4:
            raise ValueError("bin_indices must have length 4")
        flat = 0
        for idx, n_bins in zip(bin_indices, self._spec.bins):
            if idx < 0 or idx >= n_bins:
                raise ValueError("bin index out of bounds")
            flat = flat * n_bins + idx
        return flat

    def unflatten(self, state_index: int) -> tuple[int, int, int, int]:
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
        return self.flatten(self.encode_tuple(observation))

    def get_clipping_diagnostics(self) -> ClippingDiagnostics:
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


def build_discretizer(config: DiscretizationConfig) -> StateDiscretizer:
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
    spec = discretizer.spec
    widths = tuple(float(e[1] - e[0]) for e in spec.edges)
    comparison = tuple((b, b**4) for b in (5, 10, 20))
    return DiscretizationReport(
        spec=spec,
        bin_widths=(widths[0], widths[1], widths[2], widths[3]),
        total_value_array_size=spec.num_states + 1,
        cardinality_comparison=comparison,
    )
