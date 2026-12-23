"""Episode-level descriptive statistics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ...contracts import EpisodeResult, EpisodeSummary


def summarize_episodes(episodes: Sequence[EpisodeResult]) -> EpisodeSummary:
    """Aggregate returns and lengths into mean/median/min/max and sample SD.

    Raises:
        ValueError: If the sequence is empty, lengths are not nonnegative
            integers, returns are non-finite, or fewer than two episodes are
            given (the sample standard deviation needs two observations).
    """
    if not episodes:
        raise ValueError("episodes must contain at least one result")

    for episode in episodes:
        if isinstance(episode.episode_length, bool) or not isinstance(episode.episode_length, (int, np.integer)):
            raise ValueError("episode lengths must be integers")
        if int(episode.episode_length) < 0:
            raise ValueError("episode lengths must be finite and nonnegative")

    returns = np.asarray(
        [episode.episode_return for episode in episodes],
        dtype=np.float64,
    )
    lengths = np.asarray(
        [int(episode.episode_length) for episode in episodes],
        dtype=np.int64,
    )

    if not np.isfinite(returns).all():
        raise ValueError("episode returns must be finite")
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
    """Return the expanding-then-rolling mean with a fixed window.

    The first ``window - 1`` entries average over fewer points (expanding),
    matching the usual "running average" shown in learning curves.
    """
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
