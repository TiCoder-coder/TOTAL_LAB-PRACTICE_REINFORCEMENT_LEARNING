from dataclasses import replace

import numpy as np
import pytest

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.config.evaluation_config import EvaluationConfig
from src.lab.lab_1.src.contracts import (
    CoverageDiagnostics,
    EpisodeResult,
    RunMetadata,
    SamplingResult,
    TransitionRecord,
)
from src.lab.lab_1.src.dynamic_programming.policy_iteration import policy_iteration
from src.lab.lab_1.src.dynamic_programming.value_iteration import value_iteration
from src.lab.lab_1.src.evaluation.evaluate_rollouts import compare_policies
from src.lab.lab_1.src.evaluation.metrics import (
    compare_planning_results,
    comparison_summary,
    summarize_episodes,
    summarize_evaluation,
)
from src.lab.lab_1.src.mdp.discretization import build_discretizer
from src.lab.lab_1.src.mdp.empirical_model import (
    assess_model_predictions,
    estimate_empirical_mdp,
    validate_empirical_mdp,
)


def _dummy_metadata() -> RunMetadata:
    return RunMetadata(
        run_id="test",
        timestamp="2026-12-12T00:00:00Z",
        python_version="3.13",
        library_versions={},
        configuration={},
        configuration_fingerprint="cfg",
        seed_streams={},
        environment_ids=("CartPole-v1",),
        execution_status="OK",
        stop_reason=None,
        source_revision=None,
    )


def _make_sampling(records: list[TransitionRecord], spec_fp: str, env_id: str = "CartPole-v1") -> SamplingResult:
    cov = CoverageDiagnostics(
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
        coverage=cov,
        spec_fingerprint=spec_fp,
        environment_id=env_id,
        sample_cap=len(records),
        collection_cutoff=False,
        run_metadata=_dummy_metadata(),
    )


def test_empirical_model_consistency_and_validation_fixes() -> None:
    disc = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    other_disc = build_discretizer(DiscretizationConfig(bins=(3, 3, 3, 3)))

    rec_a = [TransitionRecord(0, 0, 1.0, disc.terminal_index, True, False, 0, 0, 0)]
    rec_b = [TransitionRecord(0, 0, 2.0, disc.terminal_index, True, False, 0, 0, 0)]

    samples_a = _make_sampling(rec_a, disc.fingerprint)
    samples_b = _make_sampling(rec_b, disc.fingerprint)

    with pytest.raises(ValueError, match="spec_fingerprint"):
        estimate_empirical_mdp(samples_a, other_disc)

    model_a = estimate_empirical_mdp(samples_a, disc)
    model_b = estimate_empirical_mdp(samples_b, disc)
    assert model_a.num_actions == 2
    assert not bool(model_a.known_action_mask[0, 1])
    assert model_a.model_fingerprint != model_b.model_fingerprint

    empty_offsets_model = replace(model_a, row_offsets=np.empty(0, dtype=np.int64))
    rep_empty = validate_empirical_mdp(empty_offsets_model)
    assert not rep_empty.is_valid

    rec_two = [
        TransitionRecord(0, 0, 1.0, 1, False, False, 0, 0, 0),
        TransitionRecord(0, 1, 1.0, 1, False, False, 0, 1, 1),
    ]
    model_two = estimate_empirical_mdp(_make_sampling(rec_two, disc.fingerprint), disc)
    swapped_visits = model_two.visit_counts.copy()
    swapped_visits[0, 0] = 2
    swapped_visits[0, 1] = 0
    bad_row_model = replace(
        model_two,
        visit_counts=swapped_visits,
        known_action_mask=(swapped_visits > 0),
    )
    rep_bad_row = validate_empirical_mdp(bad_row_model)
    assert not rep_bad_row.is_valid

    heldout_wrong = _make_sampling(rec_a, other_disc.fingerprint)
    with pytest.raises(ValueError, match="spec_fingerprint"):
        assess_model_predictions(model_a, heldout_wrong)


def test_solvers_validate_model_and_pi_budget_consistency() -> None:
    disc = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    rec = [
        TransitionRecord(0, 0, 1.0, disc.terminal_index, True, False, 0, 0, 0),
        TransitionRecord(0, 1, 1.0, 1, False, False, 1, 0, 1),
        TransitionRecord(1, 0, 1.0, 1, False, False, 1, 1, 2),
        TransitionRecord(1, 1, 1.0, disc.terminal_index, True, False, 1, 2, 3),
    ]
    model = estimate_empirical_mdp(_make_sampling(rec, disc.fingerprint), disc)
    invalid_model = replace(model, row_offsets=np.empty(0, dtype=np.int64))
    cfg = DPConfig(pi_max_outer_iterations=1)

    with pytest.raises(ValueError, match="invalid empirical model"):
        value_iteration(invalid_model, cfg)
    with pytest.raises(ValueError, match="invalid empirical model"):
        policy_iteration(invalid_model, cfg)

    vi_res = value_iteration(model, DPConfig())
    pi_res = policy_iteration(model, cfg)
    assert vi_res.cpu_time_seconds is not None and vi_res.peak_memory_bytes is not None
    assert vi_res.gpu_time_seconds is None
    assert pi_res.values_policy_consistent
    assert pi_res.policy[0] == 0


def test_evaluate_rollouts_fallback_and_metrics_fixes() -> None:
    disc = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    rec = [
        TransitionRecord(0, 0, 1.0, disc.terminal_index, True, False, 0, 0, 0),
    ]
    model = estimate_empirical_mdp(_make_sampling(rec, disc.fingerprint), disc)
    dp_cfg = DPConfig()
    vi_res = value_iteration(model, dp_cfg)
    pi_res = policy_iteration(model, dp_cfg)
    eval_cfg = EvaluationConfig(
        episodes_per_policy=3,
        rolling_window=2,
        policy_ids=("baseline_rnd", "solver_vi", "solver_pi"),
    )

    cmp_res = compare_policies(model, vi_res, pi_res, disc, EnvironmentConfig(), dp_cfg, eval_cfg)
    ev_vi = cmp_res.evaluations[1]
    assert ev_vi.policy_id == "solver_vi"
    expected_fb = sum(int(ep.fallback_steps or 0) for ep in ev_vi.episodes)
    assert ev_vi.fallback_decisions == expected_fb
    assert ev_vi.fallback_decisions > 0
    assert cmp_res.comparison_summary["solver_vi_minus_baseline_rnd"] is not None

    bad_ep = [
        EpisodeResult("CartPole-v1", "p", 0, 1, 2, 10.0, 3.5, True, False, 0),
        EpisodeResult("CartPole-v1", "p", 1, 3, 4, 12.0, 4, True, False, 0),
    ]
    with pytest.raises(ValueError, match="integers"):
        summarize_episodes(bad_ep)

    vi_short = replace(vi_res, values=vi_res.values[:2])
    with pytest.raises(ValueError, match="shapes"):
        compare_planning_results(vi_short, pi_res)

    dummy_evals = [
        summarize_evaluation("a", [EpisodeResult("CartPole-v1", "a", i, i, i, 10.0, 10, True, False, None) for i in range(2)], None, "s", "e", "p", _dummy_metadata()),
        summarize_evaluation("b", [EpisodeResult("CartPole-v1", "b", i, i, i, 20.0, 20, True, False, 0) for i in range(2)], 0, "s", "e", "p", _dummy_metadata()),
        summarize_evaluation("c", [EpisodeResult("CartPole-v1", "c", i, i, i, 15.0, 15, True, False, 0) for i in range(2)], 0, "s", "e", "p", _dummy_metadata()),
    ]
    summ = comparison_summary(dummy_evals)
    assert summ["b_minus_a"] == pytest.approx(10.0)
