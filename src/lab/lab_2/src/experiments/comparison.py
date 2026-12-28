"""Local M05 orchestration. Launch from the repository root with python -m."""

import argparse
import os
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, fields, replace
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
from statistics import mean, stdev

from ...config.experiment_config import ExperimentConfig, build_seed_schedule
from ..algorithms.q_learning import train_q_learning
from ..algorithms.sarsa import train_sarsa
from ..contracts import EvaluationRow, RunSummary
from ..environments.factory import inspect_env, make_env
from ..evaluation.evaluate import evaluate_greedy
from ..visualization.terminal import Dashboard, due
from . import results
from .history import validate_history


def _execute(config, key, directory, report):
    cfg = results.project(config, key)
    seeds = build_seed_schedule(key.base_seed, cfg.evaluation_episodes)
    counts = Counter()
    pid = os.getpid()

    def progress(phase, current, total, metrics=""):
        report((key, pid, phase, f"{current}/{total}", metrics))

    def training(snapshot):
        i = snapshot["completed"]
        if due(i, cfg.training_episodes):
            recent = snapshot["history"][-500:]
            rate = mean(row.result.outcome == "goal" for row in recent)
            progress("train", i, cfg.training_episodes,
                     f"ε={recent[-1].epsilon_used:.4f} wins={rate:.1%} n={len(recent)}")

    def evaluated(row):
        counts[row.outcome] += 1
        if due(row.episode, cfg.evaluation_episodes):
            progress("eval", row.episode, cfg.evaluation_episodes,
                     f"goal={counts['goal']} hole={counts['hole']} timeout={counts['timeout']}")

    trainer = train_q_learning if key.algorithm == "q_learning" else train_sarsa
    progress("train", 0, cfg.training_episodes)
    with closing(make_env(cfg)) as env:
        info = inspect_env(env)
        run = trainer(env, cfg, seeds, episode_callback=training)
    if (run.run_key, run.config, run.seeds) != (key, cfg, seeds):
        raise ValueError("trainer returned wrong key, config or schedule")
    progress("eval", 0, cfg.evaluation_episodes)
    with closing(make_env(cfg)) as env:
        if inspect_env(env) != info:
            raise ValueError("environment changed between phases")
        episodes = evaluate_greedy(env, run.q_table, seeds, on_episode=evaluated)
    rows = tuple(EvaluationRow(key, i, seeds.eval_env_seeds[i-1], seeds.eval_policy_seeds[i-1], row)
                 for i, row in enumerate(episodes, 1))
    progress("save", 0, 1)
    return results.save_run(directory, run, rows)


def _accept(session, key, files, dashboard):
    session.artifacts[key] = files
    try:
        results.read_key(session, key)
    except Exception:
        del session.artifacts[key]
        raise
    results.publish(session)
    dashboard.verified(key)


def _parallel(session, keys, workers, dashboard):
    ctx = get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        events = manager.Queue()
        pending = {pool.submit(_execute, session.config, k, session.directory, events.put): k
                   for k in keys}
        errors = []
        while pending:
            finished, _ = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
            while True:
                try:
                    dashboard.update(events.get_nowait())
                except Empty:
                    break
            for future in finished:
                key = pending.pop(future)
                try:
                    _accept(session, key, future.result(), dashboard)
                except Exception as exc:
                    errors.append(f"{key}: {exc}")
                    dashboard.update((key, "-", "failed", "-", str(exc)))
        if errors:
            raise RuntimeError("\n".join(errors))


def run_comparison(config, *, max_workers=1, output_root=None, resume=None):
    """Start an isolated session or recover verified keys from a partial session."""
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if resume is None:
        root = Path(output_root or results.ROOT / "experiments/runs").resolve()
        directory = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f_m05_comparison")
        session = results.new_session(directory, config)
        directory.mkdir(parents=True)
    else:
        session = results.resume_partial(Path(resume).resolve(), config)
    results.publish(session)
    keys = [k for k in session.run_keys if k not in session.artifacts]
    dashboard = Dashboard(session, max_workers)
    try:
        with dashboard.live:
            if max_workers == 1:
                for key in keys:
                    try:
                        files = _execute(config, key, session.directory, dashboard.update)
                        _accept(session, key, files, dashboard)
                    except Exception as exc:
                        raise RuntimeError(f"{key}: {exc}") from exc
            elif keys:
                _parallel(session, keys, max_workers, dashboard)
        if set(session.artifacts) != set(session.run_keys):
            raise ValueError("incomplete grid")
        for key in session.run_keys:
            results.read_key(session, key)
    except BaseException as exc:
        results.publish(session, failure=f"{type(exc).__name__}: {exc}")
        raise
    complete = replace(session, status="complete")
    results.publish(complete)
    return complete


@dataclass(frozen=True)
class ComparisonSummary:
    summaries: tuple[RunSummary, ...]
    contrasts: dict
    statistics: dict


def _summary(key, phase, rows):
    counts = Counter(row.outcome for row in rows)
    return RunSummary(key, phase, rows[0].episode, rows[-1].episode, len(rows),
                      sum(r.reward_sum for r in rows), counts["goal"], counts["hole"],
                      counts["timeout"], mean(r.steps for r in rows))


def _validate_training_conditions(by_key, keys):
    """Compare shared fields symmetrically in grid order, then check each run."""
    for field in fields(ExperimentConfig):
        if field.name in ("decays", "base_seeds"):
            continue
        groups = defaultdict(list)
        for key in keys:
            groups[getattr(by_key[key].config, field.name)].append(str(key))
        if len(groups) > 1:
            details = "; ".join(
                f"{field.name}={value!r} for {', '.join(members)}"
                for value, members in groups.items()
            )
            raise ValueError(f"Incompatible experiment configuration: {details}")

    for key in keys:
        run = by_key[key]
        cfg = run.config
        if cfg.base_seeds != (key.base_seed,):
            raise ValueError(f"base_seeds={cfg.base_seeds} inconsistent with {key}")
        if len(cfg.decays) != 1 or format(cfg.decays[0], ".15g") != key.decay_id:
            raise ValueError(f"decays={cfg.decays} inconsistent with {key}")
        if run.seeds != build_seed_schedule(key.base_seed, cfg.evaluation_episodes):
            raise ValueError(f"Seed schedule mismatch: {key}")
        if len(run.history) != cfg.training_episodes:
            raise ValueError(f"Training history length mismatch: {key}, "
                             f"expected {cfg.training_episodes}, received {len(run.history)}")


def compare_by_seed(all_runs, eval_rows):
    """Compute paired goal-rate differences in percentage points across matched seeds."""
    runs = tuple(all_runs)
    if not runs:
        raise ValueError("empty comparison")
    by_key = {r.run_key: r for r in runs}
    decays = sorted({float(k.decay_id) for k in by_key})
    seeds = sorted({k.base_seed for k in by_key})
    config = replace(runs[0].config, decays=tuple(decays), base_seeds=tuple(seeds))
    keys = results.grid(config)
    groups = defaultdict(list)
    for row in eval_rows:
        groups[row.run_key].append(row)
    if len(by_key) != len(runs) or set(keys) != set(by_key) or set(groups) != set(keys):
        raise ValueError("duplicate or missing run keys")
    _validate_training_conditions(by_key, keys)
    summaries = []
    rates = {}
    for key in keys:
        run = by_key[key]
        training = [row.result for row in validate_history(run.history, key)]
        results.validate_rows(key, run.seeds, groups[key])
        evaluation = [row.result for row in groups[key]]
        for phase, rows in (("training", training), ("training", training[:config.window]),
                            ("training", training[-config.window:]), ("greedy", evaluation)):
            item = _summary(key, phase, rows)
            interval = (phase, item.first_episode, item.last_episode)
            index = (interval, key.algorithm, float(key.decay_id), key.base_seed)
            if index not in rates:
                summaries.append(item)
                rates[index] = item.goals / item.episodes
    contrasts = {}
    for (interval, algo, decay, seed), rate in rates.items():
        if algo == "q_learning":
            contrasts[interval, "K08", decay, seed] = 100 * (rate - rates[interval, "sarsa", decay, seed])
        if len(decays) == 2 and decay == decays[1]:
            contrasts[interval, "K09", algo, seed] = 100 * (rate - rates[interval, algo, decays[0], seed])
    paired = defaultdict(list)
    for index, delta in contrasts.items():
        paired[index[:-1]].append(delta)
    stats = {k: dict(mean=mean(v), sd=stdev(v) if len(v) > 1 else None,
                     positive=sum(x > 0 for x in v), ties=v.count(0), negative=sum(x < 0 for x in v))
             for k, v in paired.items()}
    return ComparisonSummary(tuple(summaries), contrasts, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="1 sequential, >1 independent processes")
    parser.add_argument("--resume", type=Path, help="directory of a matching partial session")
    parser.add_argument("--benchmark", action="store_true", help="4 keys, seed 0, 2000 training episodes")
    args = parser.parse_args()
    cfg = ExperimentConfig()
    root = results.ROOT / "experiments/runs"
    if args.benchmark:
        cfg = replace(cfg, training_episodes=2000, base_seeds=(0,))
        root /= "benchmarks"
    session = run_comparison(cfg, max_workers=args.workers, output_root=root, resume=args.resume)
    print(f"Verified {len(session.run_keys)} runs in {session.directory}")
    runs = results.load_runs(session, "q_learning") + results.load_runs(session, "sarsa")
    summary = compare_by_seed(runs, results.load_evaluation(session))
    print("Greedy evaluation · mean across seeds")
    for algorithm in ("q_learning", "sarsa"):
        for decay in cfg.decays:
            rows = [s for s in summary.summaries if s.phase == "greedy"
                    and s.key.algorithm == algorithm and float(s.key.decay_id) == decay]
            rates = [mean(getattr(s, field) / s.episodes for s in rows)
                     for field in ("goals", "holes", "timeouts")]
            print(f"{algorithm} decay={decay} goal={rates[0]:.2%} hole={rates[1]:.2%} "
                  f"timeout={rates[2]:.2%} steps={mean(s.mean_steps for s in rows):.2f}")


if __name__ == "__main__":
    main()
