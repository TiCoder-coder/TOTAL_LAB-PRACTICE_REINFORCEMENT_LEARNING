from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from ..contracts import BaselineResult


def plot_random_baseline(result: BaselineResult, env_id: str) -> Figure:
    episodes = tuple(episode for episode in result.episodes if episode.env_id == env_id)
    if not episodes:
        raise ValueError(f"No baseline episodes found for {env_id!r}")

    returns = np.asarray([episode.episode_return for episode in episodes], dtype=np.float64)
    rolling = result.rolling_means.get(env_id)
    if rolling is None:
        raise ValueError(f"Rolling mean is missing for {env_id!r}")
    rolling = np.asarray(rolling, dtype=np.float64)
    if rolling.shape != returns.shape:
        raise ValueError(f"Rolling mean is missing or has an invalid length for {env_id!r}")
    if not np.isfinite(returns).all() or not np.isfinite(rolling).all():
        raise ValueError("Baseline plot data must be finite")

    episode_numbers = np.arange(1, len(returns) + 1)
    figure = Figure(figsize=(9, 4.5))
    axis = figure.subplots()
    axis.plot(episode_numbers, returns, alpha=0.35, label="Episode return")
    axis.plot(episode_numbers, rolling, linewidth=2.0, label="Rolling mean")
    axis.set_title(f"Random Agent baseline — {env_id}")
    axis.set_xlabel("Episode")
    axis.set_ylabel("Undiscounted episode return")
    axis.set_xlim(1, max(2, len(returns)))
    axis.set_xticks(
        np.unique(np.linspace(1, len(returns), min(6, len(returns)), dtype=int))
    )
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure
