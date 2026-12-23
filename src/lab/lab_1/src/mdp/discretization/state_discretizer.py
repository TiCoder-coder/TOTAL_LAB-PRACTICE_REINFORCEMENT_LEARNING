"""Mapping continuous observations to integer state indices."""

from __future__ import annotations

import numpy as np

from .spec import ClippingDiagnostics, DiscretizationSpec


class StateDiscretizer:
    """Encode 4-dimensional observations into a flat state index.

    The state index is ``flatten(bin_indices)`` in row-major order, with
    ``terminal_index == num_states`` reserved for absorbing terminal states.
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
        """Encode without recording clipping statistics."""
        arr = np.asarray(observation, dtype=np.float64)
        if arr.shape != (4,):
            raise ValueError(f"Expected observation shape (4,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation must contain only finite values")
        return self.flatten(self._bin_indices(arr, clip_counts=None))

    def encode_tuple(self, observation: np.ndarray) -> tuple[int, int, int, int]:
        """Encode to bin indices, recording clipping statistics."""
        arr = self._validate_observation(observation)
        self._total_encoded += 1
        return self._bin_indices(arr, clip_counts=self._clipped_counts)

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
