"""Tests for training history validation and rolling win-rate (TC26–TC27)."""

from __future__ import annotations

import pytest

from src.lab.lab_2.src.contracts import EpisodeResult, RunKey, TrainingRow
from src.lab.lab_2.src.experiments.history import summarize, validate_history


def make_row(episode: int, outcome: str, key: RunKey | None = None) -> TrainingRow:
    run_key = key or RunKey("q_learning", "0.999", 0)
    reward_sum = 1.0 if outcome == "goal" else 0.0
    result = EpisodeResult(
        episode=episode,
        reward_sum=reward_sum,
        steps=3,
        terminated=outcome != "timeout",
        truncated=outcome == "timeout",
        outcome=outcome,
    )
    return TrainingRow(run_key=run_key, result=result, epsilon_used=0.5)


def history_from(outcomes: list[str], key: RunKey | None = None) -> list[TrainingRow]:
    return [make_row(i, outcome, key) for i, outcome in enumerate(outcomes, 1)]


def test_tc26_minimum_and_full_window():
    rows = history_from(["hole", "goal", "goal"])
    series_w1 = summarize(rows, 1)
    assert series_w1.ending_episodes == (1, 2, 3)
    assert series_w1.win_rates == (0.0, 1.0, 1.0)
    series_w3 = summarize(rows, 3)
    assert series_w3.ending_episodes == (3,)
    assert series_w3.win_rates == (2 / 3,)


def test_rolling_sum_example():
    series = summarize(history_from(["hole", "goal", "goal", "hole"]), 2)
    assert series.ending_episodes == (2, 3, 4)
    assert series.win_rates == (0.5, 1.0, 0.5)


def test_window_larger_than_history_rejected():
    with pytest.raises(ValueError):
        summarize(history_from(["goal", "hole"]), 3)


def test_tc27_missing_or_duplicate_episode_rejected():
    key = RunKey("q_learning", "0.999", 0)
    for episodes in ([1, 2, 4], [1, 2, 2]):
        rows = [make_row(episode, "goal", key) if episode != 4 else make_row(4, "goal", key) for episode in episodes]
        with pytest.raises(ValueError):
            summarize(rows, 2)
    with pytest.raises(ValueError, match="position 3"):
        summarize([make_row(1, "goal", key), make_row(2, "hole", key), make_row(4, "goal", key)], 2)


def test_mixed_run_key_rejected():
    key_a = RunKey("q_learning", "0.999", 0)
    key_b = RunKey("q_learning", "0.9999", 0)
    rows = [make_row(1, "goal", key_a), make_row(2, "goal", key_b)]
    with pytest.raises(ValueError, match="run_key mismatch at history position 2"):
        validate_history(rows, key_a)


def test_episode_timeout_counts_as_complete_row():
    series = summarize(history_from(["timeout", "hole", "goal"]), 1)
    assert series.win_rates == (0.0, 0.0, 1.0)
