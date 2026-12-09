from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..contracts import EpisodeResult, EpisodeSummary


def summarize_episodes(episodes: Sequence[EpisodeResult]) -> EpisodeSummary:
    if not episodes:
        raise ValueError("episodes must contain at least one result")

    returns = np.asarray(
        [episode.episode_return for episode in episodes],
        dtype=np.float64,
    )
    lengths = np.asarray(
        [episode.episode_length for episode in episodes],
        dtype=np.float64,
    )

    if not np.isfinite(returns).all():
        raise ValueError("episode returns must be finite")
    if not np.isfinite(lengths).all() or (lengths < 0).any():
        raise ValueError("episode lengths must be finite and nonnegative")
    if len(episodes) < 2:
        raise ValueError("at least two episodes are required for sample standard deviation")

    return EpisodeSummary(
        episode_count=len(episodes),
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns, ddof=1)),
        median_return=float(np.median(returns)),
        min_return=float(np.min(returns)),
        max_return=float(np.max(returns)),
        mean_length=float(np.mean(lengths)),
        std_length=float(np.std(lengths, ddof=1)),
        min_length=int(np.min(lengths)),
        max_length=int(np.max(lengths)),
    )


def rolling_mean(
    values: NDArray[np.floating],
    window: int,
) -> NDArray[np.float64]:
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if type(window) is not int or window <= 0:
        raise ValueError("window must be a positive integer")

    numeric_values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError("values must be finite")
    if numeric_values.size == 0:
        return np.empty(0, dtype=np.float64)

    indices = np.arange(numeric_values.size)
    starts = np.maximum(indices - window + 1, 0)
    cumulative = np.cumsum(numeric_values)
    sums = cumulative.copy()
    has_previous = starts > 0
    sums[has_previous] -= cumulative[starts[has_previous] - 1]
    counts = indices - starts + 1
    return sums / counts
