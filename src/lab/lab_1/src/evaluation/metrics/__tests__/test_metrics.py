import numpy as np
import pytest

from src.lab.lab_1.src.contracts import EpisodeResult
from src.lab.lab_1.src.evaluation.metrics import (
    format_metric,
    rolling_mean,
    summarize_episodes,
)


def _episode(index: int, episode_return: float, length: int) -> EpisodeResult:
    return EpisodeResult(
        env_id="CartPole-v1",
        policy_id="random",
        episode_index=index,
        reset_seed=index,
        action_seed=index + 100,
        episode_return=episode_return,
        episode_length=length,
        terminated=True,
        truncated=False,
        fallback_steps=None,
    )


def test_summarize_episodes_matches_numpy_reference() -> None:
    episodes = [_episode(0, 10.0, 20), _episode(1, 20.0, 30), _episode(2, 30.0, 40)]
    summary = summarize_episodes(episodes)
    returns = np.array([10.0, 20.0, 30.0])
    lengths = np.array([20, 30, 40])
    assert summary.episode_count == 3
    assert summary.mean_return == pytest.approx(returns.mean())
    assert summary.std_return == pytest.approx(returns.std(ddof=1))
    assert summary.median_return == pytest.approx(20.0)
    assert summary.min_return == 10.0 and summary.max_return == 30.0
    assert summary.mean_length == pytest.approx(lengths.mean())
    assert summary.std_length == pytest.approx(lengths.std(ddof=1))
    assert summary.min_length == 20 and summary.max_length == 40


def test_summarize_episodes_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarize_episodes([])
    with pytest.raises(ValueError, match="at least two"):
        summarize_episodes([_episode(0, 1.0, 5)])
    with pytest.raises(ValueError, match="finite"):
        summarize_episodes([_episode(0, float("nan"), 5), _episode(1, 1.0, 5)])
    with pytest.raises(ValueError, match="nonnegative"):
        summarize_episodes([_episode(0, 1.0, -1), _episode(1, 1.0, 5)])


def test_rolling_mean_is_expanding_then_fixed_window() -> None:
    values = np.array([1.0, 3.0, 5.0, 7.0])
    result = rolling_mean(values, 2)
    assert result.tolist() == pytest.approx([1.0, 2.0, 4.0, 6.0])
    assert rolling_mean(np.array([4.0]), 3).tolist() == pytest.approx([4.0])
    assert rolling_mean(np.array([], dtype=np.float64), 3).size == 0


def test_rolling_mean_validates_arguments() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        rolling_mean(np.zeros((2, 2)), 2)
    with pytest.raises(ValueError, match="window"):
        rolling_mean(np.zeros(3), 0)
    with pytest.raises(ValueError, match="finite"):
        rolling_mean(np.array([1.0, np.inf]), 2)


def test_format_metric_is_stable_for_floats_and_ints() -> None:
    assert format_metric(1.23456, precision=2) == format_metric(1.23456, precision=2)
    assert "1.23" in format_metric(1.23456, precision=2)
    assert format_metric(10) == "10"
