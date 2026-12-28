import numpy as np
import pytest

from src.lab.lab_2.src.contracts import CurveSeries, RunKey
from src.lab.lab_2.src.visualization.learning_curves import plot_decay_comparison, plot_learning_curves
from src.lab.lab_2.src.visualization.terminal import due


def test_progress_boundaries():
    for total, expected in [(50, [50]), (200, [100, 200]), (250, [100, 200, 250])]:
        assert [i for i in range(total + 1) if due(i, total)] == expected


def test_curve_alignment_and_sample_band():
    curves = [CurveSeries(RunKey(a, d, s), 2, (2, 3, 4), (0., float(s), 1.))
              for a in ("q_learning", "sarsa") for d in ("0.999", "0.9999") for s in (0, 1)]
    ax = plot_learning_curves(curves, 0.999).axes[0]
    assert len(ax.lines) == len(ax.collections) == 2
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0., 0.5, 1.])
    assert len(plot_decay_comparison(curves).axes) == 2
    with pytest.raises(ValueError):
        plot_decay_comparison(curves[:-1])
