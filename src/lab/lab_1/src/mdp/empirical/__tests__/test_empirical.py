import numpy as np
import pytest

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.src.contracts import (
    CoverageDiagnostics,
    RunMetadata,
    SamplingResult,
    TransitionRecord,
)
from src.lab.lab_1.src.mdp.discretization import build_discretizer
from src.lab.lab_1.src.mdp.empirical import (
    assess_model_predictions,
    estimate_empirical_mdp,
    model_fingerprint,
    resolve_action_count,
    validate_empirical_mdp,
)


def _metadata() -> RunMetadata:
    return RunMetadata(
        run_id="empirical",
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


def _sampling(records, spec_fp: str) -> SamplingResult:
    coverage = CoverageDiagnostics(
        total_transitions=len(records),
        unique_ordinary_states=len({r.state_index for r in records}),
        unique_state_action_pairs=len({(r.state_index, r.action_index) for r in records}),
        successor_edges=len({(r.state_index, r.action_index, r.next_state_index) for r in records}),
        min_visits_per_known_pair=1,
        median_visits_per_known_pair=1.0,
        max_visits_per_known_pair=1,
        natural_terminations=sum(1 for r in records if r.terminated),
        truncations=sum(1 for r in records if r.truncated and not r.terminated),
        clipped_per_dimension=(0, 0, 0, 0),
        clipping_rate_per_dimension=(0.0, 0.0, 0.0, 0.0),
        unsupported_state_percentage=0.0,
        checkpoint_coverage=(),
    )
    return SamplingResult(
        transitions=tuple(records),
        coverage=coverage,
        spec_fingerprint=spec_fp,
        environment_id="CartPole-v1",
        sample_cap=len(records),
        collection_cutoff=False,
        run_metadata=_metadata(),
    )


def _records(terminal_index: int):
    return [
        TransitionRecord(0, 0, 1.0, 1, False, False, 0, 0, 0),
        TransitionRecord(0, 0, 3.0, 1, False, False, 0, 1, 1),
        TransitionRecord(0, 0, 2.0, terminal_index, True, False, 0, 2, 2),
    ]


def test_estimate_builds_csr_model_with_normalized_rows() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    samples = _sampling(_records(discretizer.terminal_index), discretizer.fingerprint)
    model = estimate_empirical_mdp(samples, discretizer)

    assert model.num_states == discretizer.num_states
    assert model.terminal_index == discretizer.terminal_index
    assert model.known_action_mask[0, 0]
    assert not model.known_action_mask[0, 1]
    assert np.isnan(model.expected_rewards[0, 1])
    assert model.expected_rewards[0, 0] == pytest.approx(2.0)
    assert model.visit_counts[0, 0] == 3
    row = 0
    start, stop = model.row_offsets[row], model.row_offsets[row + 1]
    assert model.probabilities[start:stop].sum() == pytest.approx(1.0)


def test_estimate_rejects_fingerprint_mismatch_and_empty_samples() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    other = build_discretizer(DiscretizationConfig(bins=(3, 3, 3, 3)))
    samples = _sampling(_records(discretizer.terminal_index), discretizer.fingerprint)
    with pytest.raises(ValueError, match="spec_fingerprint"):
        estimate_empirical_mdp(samples, other)
    empty = _sampling([], discretizer.fingerprint)
    with pytest.raises(ValueError, match="at least one transition"):
        estimate_empirical_mdp(empty, discretizer)


def test_model_fingerprint_is_deterministic_and_data_sensitive() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    first = estimate_empirical_mdp(_sampling(_records(discretizer.terminal_index), discretizer.fingerprint), discretizer)
    second = estimate_empirical_mdp(_sampling(_records(discretizer.terminal_index), discretizer.fingerprint), discretizer)
    changed = estimate_empirical_mdp(
        _sampling([TransitionRecord(0, 0, 9.0, 1, False, False, 0, 0, 0)], discretizer.fingerprint),
        discretizer,
    )
    assert first.model_fingerprint == second.model_fingerprint
    assert first.model_fingerprint != changed.model_fingerprint
    assert model_fingerprint(
        1, 2, 1,
        np.array([1, 0]),
        np.array([1.0, 1.0]),
        np.array([1, 1]),
        np.array([[1, 1]]),
        np.array([[2.0, 1.0]]),
        "spec",
    ) == model_fingerprint(
        1, 2, 1,
        np.array([1, 0]),
        np.array([1.0, 1.0]),
        np.array([1, 1]),
        np.array([[1, 1]]),
        np.array([[2.0, 1.0]]),
        "spec",
    )


def test_validate_accepts_estimated_model() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    model = estimate_empirical_mdp(_sampling(_records(discretizer.terminal_index), discretizer.fingerprint), discretizer)
    report = validate_empirical_mdp(model)
    assert report.is_valid, report.issues
    assert report.max_row_sum_error <= 1e-9
    assert report.count_conservation_error == 0
    assert report.known_row_count == 1
    assert report.unknown_row_count == model.num_states * model.num_actions - 1


def test_validate_rejects_broken_models() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    model = estimate_empirical_mdp(_sampling(_records(discretizer.terminal_index), discretizer.fingerprint), discretizer)
    from dataclasses import replace

    bad_offsets = replace(model, row_offsets=np.empty(0, dtype=np.int64))
    assert not validate_empirical_mdp(bad_offsets).is_valid

    bad_probabilities = replace(model, probabilities=model.probabilities * 2.0)
    report = validate_empirical_mdp(bad_probabilities)
    assert not report.is_valid
    assert report.max_row_sum_error > 1e-9

    bad_rewards = model.expected_rewards.copy()
    bad_rewards[0, 1] = 0.0
    report_rewards = validate_empirical_mdp(replace(model, expected_rewards=bad_rewards))
    assert not report_rewards.is_valid


def test_assess_predictions_on_heldout_sample() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    train = _sampling(_records(discretizer.terminal_index), discretizer.fingerprint)
    model = estimate_empirical_mdp(train, discretizer)
    report = assess_model_predictions(model, train)
    assert report.heldout_transitions == len(train.transitions)
    assert report.covered_pairs == len(train.transitions)
    assert report.covered_pair_rate == pytest.approx(1.0)
    assert 0.0 <= report.successor_support_rate <= 1.0
    assert report.mean_assigned_probability > 0.0
    assert report.unsupported_observations == ()

    other = build_discretizer(DiscretizationConfig(bins=(3, 3, 3, 3)))
    mismatched = _sampling(_records(other.terminal_index), other.fingerprint)
    with pytest.raises(ValueError, match="spec_fingerprint"):
        assess_model_predictions(model, mismatched)


def test_resolve_action_count_prefers_explicit_argument() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    samples = _sampling(_records(discretizer.terminal_index), discretizer.fingerprint)
    assert resolve_action_count(samples, samples.transitions, 7) == 7
    with pytest.raises(ValueError):
        resolve_action_count(samples, samples.transitions, 0)
