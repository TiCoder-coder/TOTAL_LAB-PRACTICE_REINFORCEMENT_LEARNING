import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.contracts import (
    EmpiricalMDP,
    RunMetadata,
    SamplingResult,
    TransitionRecord,
)
from src.lab.lab_1.src.dynamic_programming.bellman import (
    action_value,
    optimality_backup,
    optimality_residual,
)
from src.lab.lab_1.src.dynamic_programming.policy_iteration import policy_iteration
from src.lab.lab_1.src.dynamic_programming.value_iteration import value_iteration
from src.lab.lab_1.src.evaluation.metrics import compare_planning_results
from src.lab.lab_1.src.mdp.discretization import build_discretizer
from src.lab.lab_1.src.mdp.empirical_model import (
    assess_model_predictions,
    estimate_empirical_mdp,
    validate_empirical_mdp,
)
from src.lab.lab_1.src.mdp.sampling import collect_transitions
from src.lab.lab_1.src.visualization.dp_plots import plot_planning_convergence


def _metadata() -> RunMetadata:
    return RunMetadata(
        run_id="fixture",
        timestamp="2026-12-10T00:00:00+00:00",
        python_version="3.11.9",
        library_versions={"numpy": "2.4.6"},
        configuration={},
        configuration_fingerprint="fixture-config",
        seed_streams={},
        environment_ids=("Fixture",),
        execution_status="completed",
        stop_reason=None,
        source_revision=None,
    )


def _fixture_model() -> EmpiricalMDP:
    num_states = 1
    num_actions = 2
    terminal_index = 1
    row_offsets = np.array([0, 1, 2], dtype=np.int64)
    successor_indices = np.array([1, 0], dtype=np.int64)
    probabilities = np.array([1.0, 1.0], dtype=np.float64)
    transition_counts = np.array([1, 1], dtype=np.int64)
    visit_counts = np.array([[1, 1]], dtype=np.int64)
    expected_rewards = np.array([[2.0, 1.0]], dtype=np.float64)
    known_action_mask = np.array([[True, True]])
    return EmpiricalMDP(
        num_states=num_states,
        num_actions=num_actions,
        terminal_index=terminal_index,
        row_offsets=row_offsets,
        successor_indices=successor_indices,
        probabilities=probabilities,
        transition_counts=transition_counts,
        visit_counts=visit_counts,
        expected_rewards=expected_rewards,
        known_action_mask=known_action_mask,
        spec_fingerprint="fixture-spec",
        environment_fingerprint="fixture-env",
        model_fingerprint="fixture-model",
        sampling_metadata=_metadata(),
    )


def test_dp_config_validation_and_fingerprint() -> None:
    first = DPConfig()
    second = DPConfig()
    assert first.fingerprint() == second.fingerprint()
    with pytest.raises(ValueError):
        DPConfig(gamma=1.0)
    with pytest.raises(ValueError):
        DPConfig(vi_tolerance=0.0)
    with pytest.raises(ValueError):
        DPConfig(sampling_checkpoints=(10_000, 5_000))
    with pytest.raises(ValueError):
        DPConfig(sampling_checkpoints=(300_000,))


def test_bellman_fixture_matches_hand_calculation() -> None:
    model = _fixture_model()
    values = np.zeros(2, dtype=np.float64)
    gamma = 0.9
    assert action_value(model, values, 0, 0, gamma) == pytest.approx(2.0)
    assert action_value(model, values, 0, 1, gamma) == pytest.approx(1.0)

    backup = optimality_backup(model, values, gamma)
    assert backup[0] == pytest.approx(2.0)
    assert backup[1] == pytest.approx(0.0)

    solved = np.array([10.0, 0.0], dtype=np.float64)
    assert optimality_residual(model, solved, gamma) == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError):
        action_value(model, values, 0, 5, gamma)


def test_value_and_policy_iteration_agree_on_fixture() -> None:
    model = _fixture_model()
    config = DPConfig(gamma=0.9, vi_tolerance=1e-10, pi_evaluation_tolerance=1e-12)
    vi_result = value_iteration(model, config)
    pi_result = policy_iteration(model, config)
    assert vi_result.converged
    assert pi_result.converged
    assert vi_result.values[0] == pytest.approx(10.0, abs=1e-6)
    assert pi_result.values[0] == pytest.approx(10.0, abs=1e-6)
    assert vi_result.policy[0] == 1
    assert pi_result.policy[0] == 1
    assert vi_result.policy[model.num_states] == -1
    assert pi_result.policy[model.num_states] == -1


def test_planning_comparison_requires_same_model() -> None:
    model = _fixture_model()
    config = DPConfig(gamma=0.9, vi_tolerance=1e-10, pi_evaluation_tolerance=1e-12)
    vi_result = value_iteration(model, config)
    pi_result = policy_iteration(model, config)
    comparison = compare_planning_results(vi_result, pi_result)
    assert comparison.agreed_within_tolerance
    assert comparison.max_value_difference <= 1e-6
    assert comparison.faster_algorithm in ("value_iteration", "policy_iteration")
    assert plot_planning_convergence(comparison) is not None


def test_sampling_estimation_and_validation_on_cartpole() -> None:
    environment_config = EnvironmentConfig(env_ids=("CartPole-v1",))
    discretizer = build_discretizer(DiscretizationConfig())
    config = DPConfig(sampling_checkpoints=(50, 100), sampling_hard_cap=200)

    samples = collect_transitions(
        environment_config,
        discretizer,
        config,
        episodes_per_environment=2,
    )
    assert len(samples.transitions) <= config.sampling_hard_cap
    assert samples.spec_fingerprint == discretizer.fingerprint
    assert samples.coverage.total_transitions == len(samples.transitions)
    assert samples.coverage.unique_state_action_pairs > 0
    assert samples.coverage.checkpoint_coverage

    model = estimate_empirical_mdp(samples, discretizer)
    report = validate_empirical_mdp(model)
    assert report.is_valid, report.issues
    assert report.max_row_sum_error <= 1e-9
    assert model.terminal_index == discretizer.terminal_index
    assert np.isnan(model.expected_rewards[~model.known_action_mask]).all()

    prediction = assess_model_predictions(model, samples)
    assert prediction.heldout_transitions == len(samples.transitions)
    assert prediction.covered_pair_rate > 0.0
