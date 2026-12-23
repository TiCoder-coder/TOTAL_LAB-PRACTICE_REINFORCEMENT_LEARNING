import numpy as np
import pytest

from src.lab.lab_1.src.contracts import EmpiricalMDP, RunMetadata
from src.lab.lab_1.src.dynamic_programming.operators import (
    action_value,
    action_values,
    edge_rows,
    greedy_policy_from_values,
    optimality_backup,
    optimality_residual,
    policy_backup,
    successor_expectations,
)


def _metadata() -> RunMetadata:
    return RunMetadata(
        run_id="operators",
        timestamp="2026-12-23T00:00:00+00:00",
        python_version="3.14.8",
        library_versions={},
        configuration={},
        configuration_fingerprint="cfg",
        seed_streams={},
        environment_ids=("CartPole-v1",),
        execution_status="completed",
        stop_reason=None,
        source_revision=None,
    )


def _model() -> EmpiricalMDP:
    """2 states, 2 actions; state 1 is terminal-ish absorbing.

    Row 0 = (s0, a0): R=1, s'=1 with P=1
    Row 1 = (s0, a1): unvisited
    Row 2 = (s1, a0): R=0, s'=1 with P=1 (self loop)
    Row 3 = (s1, a1): R=2, s'=terminal with P=1
    """
    return EmpiricalMDP(
        num_states=2,
        num_actions=2,
        terminal_index=2,
        row_offsets=np.array([0, 1, 1, 2, 3], dtype=np.int64),
        successor_indices=np.array([1, 1, 2], dtype=np.int64),
        probabilities=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        transition_counts=np.array([1, 1, 1], dtype=np.int64),
        visit_counts=np.array([[1, 0], [1, 1]], dtype=np.int64),
        expected_rewards=np.array([[1.0, np.nan], [0.0, 2.0]], dtype=np.float64),
        known_action_mask=np.array([[True, False], [True, True]]),
        spec_fingerprint="spec",
        environment_fingerprint="env",
        model_fingerprint="model",
        sampling_metadata=_metadata(),
    )


def test_edge_rows_matches_row_offsets() -> None:
    model = _model()
    assert edge_rows(model).tolist() == [0, 2, 3]


def test_successor_expectations_hand_calculated() -> None:
    model = _model()
    values = np.array([100.0, 3.0, 0.0])
    expectations = successor_expectations(model, values, edge_rows(model))
    assert expectations[0, 0] == pytest.approx(3.0)
    assert expectations[0, 1] == pytest.approx(0.0)
    assert expectations[1, 0] == pytest.approx(3.0)
    assert expectations[1, 1] == pytest.approx(0.0)


def test_action_value_single_pair_and_errors() -> None:
    model = _model()
    values = np.array([0.0, 3.0, 0.0])
    assert action_value(model, values, 0, 0, 0.5) == pytest.approx(1.0 + 0.5 * 3.0)
    with pytest.raises(ValueError, match="state index"):
        action_value(model, values, 2, 0, 0.9)
    with pytest.raises(ValueError, match="action index"):
        action_value(model, values, 0, 2, 0.9)
    with pytest.raises(ValueError, match="unknown"):
        action_value(model, values, 0, 1, 0.9)


def test_action_values_marks_unknown_pairs_as_negative_inf() -> None:
    model = _model()
    values = np.array([0.0, 3.0, 0.0])
    q_values = action_values(model, values, 0.5)
    assert q_values[0, 0] == pytest.approx(2.5)
    assert q_values[0, 1] == -np.inf
    assert q_values[1, 1] == pytest.approx(2.0)


def test_optimality_backup_and_residual() -> None:
    model = _model()
    values = np.array([0.0, 3.0, 0.0])
    backup = optimality_backup(model, values, 0.5)
    assert backup.shape == (3,)
    assert backup[0] == pytest.approx(2.5)
    assert backup[1] == pytest.approx(2.0)
    assert backup[2] == 0.0
    assert optimality_residual(model, backup, 0.5) == pytest.approx(
        np.max(np.abs(optimality_backup(model, backup, 0.5) - backup))
    )


def test_policy_backup_follows_policy_and_skips_negative_actions() -> None:
    model = _model()
    values = np.array([0.0, 3.0, 0.0])
    policy = np.array([0, 0, -1], dtype=np.int64)
    backup = policy_backup(model, values, policy, 0.5)
    assert backup[0] == pytest.approx(2.5)
    assert backup[1] == pytest.approx(1.5)
    assert backup[2] == 0.0


def test_greedy_policy_from_values() -> None:
    model = _model()
    values = np.array([0.0, 3.0, 0.0])
    policy = greedy_policy_from_values(model, values, 0.5)
    assert policy[0] == 0
    assert policy[1] == 1
    assert policy[2] == -1


def test_operators_do_not_mutate_inputs() -> None:
    model = _model()
    values = np.array([0.0, 3.0, 0.0])
    before = values.copy()
    optimality_backup(model, values, 0.5)
    greedy_policy_from_values(model, values, 0.5)
    assert np.array_equal(values, before)
