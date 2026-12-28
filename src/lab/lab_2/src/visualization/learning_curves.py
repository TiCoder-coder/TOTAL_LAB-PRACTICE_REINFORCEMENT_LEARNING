"""Compare rolling goal rates on aligned episode axes."""

import numpy as np
from matplotlib.figure import Figure

COLORS = ("#166B87", "#B85326")


def _draw(series, panels, groups):
    curves = {}
    for curve in series:
        k = curve.run_key
        if k in curves:
            raise ValueError("duplicate curve")
        curves[k] = curve
    if not curves:
        raise ValueError("missing series")
    first = next(iter(curves.values()))
    x = first.ending_episodes
    if not x or tuple(x) != tuple(range(first.window, first.window + len(x))):
        raise ValueError("incorrect episode axis")
    seeds = sorted({k.base_seed for k in curves})
    figure = Figure(figsize=(6 * len(panels), 4), layout="constrained")
    axes = figure.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    for ax, title, lines in zip(axes, panels, groups, strict=True):
        for color, (algorithm, decay, label) in zip(COLORS, lines, strict=True):
            selected = {k.base_seed: c for k, c in curves.items()
                        if k.algorithm == algorithm and float(k.decay_id) == decay}
            if sorted(selected) != seeds:
                raise ValueError("unpaired seeds")
            if any(c.ending_episodes != x or c.window != first.window for c in selected.values()):
                raise ValueError("unaligned rolling windows")
            y = np.asarray([selected[s].win_rates for s in seeds])
            if y.shape != (len(seeds), len(x)) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
                raise ValueError("invalid win rates")
            avg = y.mean(axis=0)
            ax.plot(x, avg, label=label, color=color)
            if len(seeds) > 1:
                sd = y.std(axis=0, ddof=1)
                ax.fill_between(x, avg - sd, avg + sd, color=color, alpha=0.14)
        ax.set(title=title, xlabel="Episode", ylim=(0, 1))
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    axes[0].set_ylabel(f"Rolling goal rate ({first.window} episodes)")
    figure.suptitle(f"{len(seeds)} seeds" + (" · mean ± 1 sample SD" if len(seeds) > 1 else ""))
    return figure


def plot_learning_curves(series, decay):
    return _draw(series, [f"ε decay = {decay}"],
                 [[("q_learning", decay, "Q-learning"), ("sarsa", decay, "SARSA")]])


def plot_decay_comparison(series):
    series = tuple(series)
    decays = sorted({float(c.run_key.decay_id) for c in series})
    if len(decays) != 2:
        raise ValueError("expected two decay values")
    return _draw(series, ["Q-learning", "SARSA"],
                 [[(a, d, str(d)) for d in decays] for a in ("q_learning", "sarsa")])
