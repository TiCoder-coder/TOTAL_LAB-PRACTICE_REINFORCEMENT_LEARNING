from dataclasses import replace

import numpy as np
import pytest

from src.lab.lab_2.config.experiment_config import ExperimentConfig
from src.lab.lab_2.src.experiments.comparison import compare_by_seed, run_comparison
from src.lab.lab_2.src.experiments.results import load_runs, load_evaluation, read_manifest


@pytest.fixture(scope="module")
def comparison_data(tmp_path_factory):
    cfg = ExperimentConfig(training_episodes=18, evaluation_episodes=4, window=5,
                           diagnostic_interval=10, base_seeds=(0, 1))
    session = run_comparison(cfg, output_root=tmp_path_factory.mktemp("conditions"))
    manifest = read_manifest(session.directory)
    runs = load_runs(manifest, "q_learning") + load_runs(manifest, "sarsa")
    return runs, load_evaluation(manifest)


@pytest.mark.parametrize("index,field,value", [(0, "gamma", 0.8), (-1, "gamma", 0.8),
                                               (1, "alpha", 0.2)])
def test_conflict_reports_both_values_in_any_order(comparison_data, index, field, value):
    runs, rows = comparison_data
    invalid = list(runs)
    run = invalid[index]
    invalid[index] = replace(run, config=replace(run.config, **{field: value}))
    messages = []
    for order in (invalid, reversed(invalid)):
        with pytest.raises(ValueError, match=field) as exc:
            compare_by_seed(order, rows)
        messages.append(str(exc.value))
    assert messages[0] == messages[1]
    assert str(run.run_key) in messages[0]
    for v in (value, getattr(run.config, field)):
        assert f"{field}={v}" in messages[0]


def test_run_conditions_report_specific_cause(comparison_data):
    runs, rows = comparison_data
    first = runs[0]
    cases = [
        (replace(first, seeds=replace(first.seeds, train_env_seed=first.seeds.train_env_seed ^ 1)),
         "Seed schedule mismatch"),
        (replace(first, history=first.history[:-1]), "expected 18, received 17"),
        (replace(first, config=replace(first.config, base_seeds=(42,))), "base_seeds"),
        (replace(first, config=replace(first.config, decays=(0.95,))), "decays"),
    ]
    for invalid, message in cases:
        with pytest.raises(ValueError, match=message):
            compare_by_seed((invalid, *runs[1:]), rows)


def test_local_grid_and_parallel(tmp_path):
    cfg = ExperimentConfig(training_episodes=18, evaluation_episodes=4, window=5,
                           diagnostic_interval=10, base_seeds=(0, 1))
    def execute(workers):
        session = run_comparison(cfg, max_workers=workers, output_root=tmp_path)
        m = read_manifest(session.directory)
        return load_runs(m, "q_learning") + load_runs(m, "sarsa"), load_evaluation(m)

    runs, rows = execute(1)
    parallel, other = execute(2)
    assert len(runs) == 8 and len(rows) == 32
    assert rows == other
    for a, b in zip(runs, parallel, strict=True):
        assert a.history == b.history
        np.testing.assert_array_equal(a.q_table, b.q_table)
        for x, y in zip(a.q_diagnostics, b.q_diagnostics, strict=True):
            np.testing.assert_array_equal(x.visits, y.visits)
            np.testing.assert_array_equal(x.q_snapshot, y.q_snapshot)
    summary = compare_by_seed(runs, rows)
    assert len(summary.summaries) == 32
    assert len(summary.contrasts) == 32
    assert summary == compare_by_seed(reversed(runs), rows)
    changed = replace(runs[0], config=replace(runs[0].config, gamma=0.8))
    for invalid in (runs[:-1], (runs[1], *runs[1:]), (changed, *runs[1:])):
        with pytest.raises(ValueError):
            compare_by_seed(invalid, rows)
    with pytest.raises(ValueError):
        compare_by_seed(runs, rows[1:])
    with pytest.raises(ValueError, match="seed or index"):
        compare_by_seed(runs, (replace(rows[0], policy_seed=rows[0].policy_seed + 1), *rows[1:]))


def test_interrupted_run_preserves_completed_key(tmp_path, monkeypatch):
    from src.lab.lab_2.src.experiments import comparison

    cfg = ExperimentConfig(training_episodes=5, evaluation_episodes=2, window=2,
                           decays=(0.999,), base_seeds=(0,))
    original = comparison.train_sarsa

    def fail(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(comparison, "train_sarsa", fail)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_comparison(cfg, output_root=tmp_path)
    folder, = tmp_path.iterdir()
    with pytest.raises(ValueError, match="complete"):
        read_manifest(folder)
    monkeypatch.setattr(comparison, "train_sarsa", original)
    monkeypatch.setattr(comparison, "train_q_learning", fail)
    assert run_comparison(cfg, resume=folder).status == "complete"


@pytest.mark.parametrize("workers", [True, 0, -1])
def test_invalid_workers(workers):
    with pytest.raises(ValueError):
        run_comparison(ExperimentConfig(), max_workers=workers)
