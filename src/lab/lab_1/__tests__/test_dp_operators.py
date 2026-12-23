import numpy as np
import pytest

from src.lab.lab_1.src.contracts import EmpiricalMDP, RunMetadata
from src.lab.lab_1.src.dynamic_programming import bellman
from src.lab.lab_1.src.dynamic_programming.operators import (
    action_value,
    action_values,
    edge_rows,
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
        environment_ids=("Fixture",),
        execution_status="completed",
        stop_reason=None,
        source_revision=None,
    )


def _fixture_model() -> EmpiricalMDP:
    return EmpiricalMDP(
        num_states=1,
        num_actions=2,
        terminal_index=1,
        row_offsets=np.array([0, 1, 2], dtype=np.int64),
        successor_indices=np.array([1, 0], dtype=np.int64),
        probabilities=np.array([1.0, 1.0], dtype=np.float64),
        transition_counts=np.array([1, 1], dtype=np.int64),
        visit_counts=np.array([[1, 1]], dtype=np.int64),
        expected_rewards=np.array([[2.0, 1.0]], dtype=np.float64),
        known_action_mask=np.array([[True, True]]),
        spec_fingerprint="spec",
        environment_fingerprint="env",
        model_fingerprint="model",
        sampling_metadata=_metadata(),
    )


def test_bellman_facade_reexports_operators() -> None:
    assert bellman.action_value is action_value
    assert bellman.action_values is action_values
    assert bellman.optimality_backup is optimality_backup
    assert bellman.policy_backup is policy_backup
    assert bellman.optimality_residual is optimality_residual


def test_successor_expectations_match_manual_sum() -> None:
    model = _fixture_model()
    values = np.array([3.0, 0.0])
    expectations = successor_expectations(model, values, edge_rows(model))
    assert expectations.shape == (1, 2)
    # action 0 -> terminal (V=0), action 1 -> state 0 (V=3)
    np.testing.assert_allclose(expectations, np.array([[0.0, 3.0]]))


def test_q_values_and_backups_are_consistent() -> None:
    model = _fixture_model()
    values = np.zeros(2)
    gamma = 0.9

    q_values = action_values(model, values, gamma)
    for action in range(model.num_actions):
        assert q_values[0, action] == pytest.approx(
            action_value(model, values, 0, action, gamma)
        )

    np.testing.assert_allclose(optimality_backup(model, values, gamma), [2.0, 0.0])
    np.testing.assert_allclose(
        policy_backup(model, values, np.array([1, -1]), gamma), [1.0, 0.0]
    )


def test_optimal_values_are_a_fixed_point() -> None:
    model = _fixture_model()
    gamma = 0.9
    optimal = np.array([10.0, 0.0])
    np.testing.assert_allclose(optimality_backup(model, optimal, gamma), optimal)
    assert optimality_residual(model, optimal, gamma) == pytest.approx(0.0, abs=1e-12)
