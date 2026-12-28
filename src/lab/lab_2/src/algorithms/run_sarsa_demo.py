"""CLI demo, checkpoint/resume store, and artifact loader for M04 SARSA."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from ...config.experiment_config import ExperimentConfig, build_seed_schedule
from ..contracts import EpisodeResult, QDiagnostic, RunKey, SeedSchedule, TrainingRow, UpdateTrace
from ..environments.factory import make_env
from .sarsa import train_sarsa

SCHEMA_VERSION = "m04-sarsa-demo-v1"
DEFAULT_RUNS_ROOT = Path("experiments/runs")


def _sha256_normalized(path: Path, is_text: bool) -> str:
    raw = path.read_bytes()
    if is_text:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _rng_state_to_json(state: tuple) -> dict[str, Any]:
    return {
        "name": state[0],
        "keys": state[1].tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def _rng_state_from_json(payload: dict[str, Any]) -> tuple:
    return (
        str(payload["name"]),
        np.array(payload["keys"], dtype=np.uint32),
        int(payload["pos"]),
        int(payload["has_gauss"]),
        float(payload["cached_gaussian"]),
    )


def _serialize_row(row: TrainingRow) -> dict[str, Any]:
    return {
        "episode": row.result.episode,
        "reward_sum": row.result.reward_sum,
        "steps": row.result.steps,
        "terminated": row.result.terminated,
        "truncated": row.result.truncated,
        "outcome": row.result.outcome,
        "epsilon_used": row.epsilon_used,
    }


def _deserialize_row(run_key: RunKey, payload: dict[str, Any]) -> TrainingRow:
    res = EpisodeResult(
        episode=int(payload["episode"]),
        reward_sum=float(payload["reward_sum"]),
        steps=int(payload["steps"]),
        terminated=bool(payload["terminated"]),
        truncated=bool(payload["truncated"]),
        outcome=payload["outcome"],
    )
    return TrainingRow(run_key=run_key, result=res, epsilon_used=float(payload["epsilon_used"]))


def _serialize_diag(diag: QDiagnostic) -> dict[str, Any]:
    return {
        "episode": diag.episode,
        "max_abs_delta": diag.max_abs_delta,
        "total_visits": int(diag.visits.sum()),
        "distinct_pairs": diag.distinct_pairs,
    }


def _serialize_trace(trace: UpdateTrace) -> dict[str, Any]:
    return {
        "transition": asdict(trace.transition),
        "next_action": trace.next_action,
        "old_q": trace.old_q,
        "bootstrap_value": trace.bootstrap_value,
        "target": trace.target,
        "td_error": trace.td_error,
        "new_q": trace.new_q,
    }


def default_demo_config(training_episodes: int = 20_000) -> ExperimentConfig:
    """Create the single-decay, single-seed ExperimentConfig for the M04 SARSA demo."""
    window = min(500, training_episodes)
    interval = min(1_000, training_episodes)
    return replace(
        ExperimentConfig(),
        decays=(0.999,),
        base_seeds=(0,),
        training_episodes=training_episodes,
        window=window,
        diagnostic_interval=interval,
    )


def run_demo(
    runs_root: Path = DEFAULT_RUNS_ROOT,
    *,
    training_episodes: int = 20_000,
    resume_dir: Path | None = None,
    checkpoint_every: int = 500,
) -> Path:
    """Run (or resume) a SARSA demo and persist validated metrics, checkpoints, and logs."""
    cfg = default_demo_config(training_episodes)
    seeds = build_seed_schedule(cfg.base_seeds[0], cfg.evaluation_episodes)
    run_key = RunKey("sarsa", format(cfg.decays[0], ".15g"), seeds.base_seed)

    if resume_dir is not None:
        run_dir = Path(resume_dir)
        meta_path = run_dir / "checkpoints" / "last_meta.json"
        npz_path = run_dir / "checkpoints" / "last.npz"
        if not meta_path.is_file() or not npz_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint in {run_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["config"] != asdict(cfg) or meta["seeds"] != asdict(seeds):
            raise ValueError("Resume config or seeds mismatch")
        ckpt = np.load(npz_path, allow_pickle=False)
        hist_lines = (run_dir / "metrics" / "history.jsonl").read_text(encoding="utf-8").splitlines()
        completed = int(meta["completed"])
        history = [_deserialize_row(run_key, json.loads(line)) for line in hist_lines[:completed]]
        diag_lines = (run_dir / "metrics" / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
        diagnostics = [
            QDiagnostic(
                int(json.loads(line)["episode"]),
                ckpt["q"],
                float(json.loads(line)["max_abs_delta"]),
                ckpt["visits"],
                int(json.loads(line)["distinct_pairs"]),
            )
            for line in diag_lines
            if int(json.loads(line)["episode"]) <= completed
        ]
        resume_state: dict[str, Any] | None = {
            "config": meta["config"],
            "seeds": meta["seeds"],
            "completed": completed,
            "q": ckpt["q"],
            "visits": ckpt["visits"],
            "previous_q": ckpt["previous_q"],
            "epsilon": float(meta["epsilon"]),
            "history": history,
            "diagnostics": diagnostics,
            "policy_rng": _rng_state_from_json(meta["policy_rng"]),
            "env_rng": meta["env_rng"],
            "trace_done": bool(meta["trace_done"]),
        }
        captured_pair: list[dict[str, Any]] = list(meta.get("trace_pair", []))
        best_rate = float(meta.get("best_rolling_goal_rate", -1.0))
        best_episode = int(meta.get("best_episode", 0))
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run_dir = Path(runs_root) / f"{stamp}_sarsa_demo"
        (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        resume_state = None
        captured_pair = []
        best_rate = -1.0
        best_episode = 0

    prev_trace: list[UpdateTrace | None] = [None]

    def _observe(trace: UpdateTrace) -> bool:
        if len(captured_pair) == 2:
            return True
        if (
            prev_trace[0] is not None
            and prev_trace[0].next_action is not None
            and prev_trace[0].transition.next_state == trace.transition.state
        ):
            captured_pair.extend([_serialize_trace(prev_trace[0]), _serialize_trace(trace)])
            return True
        prev_trace[0] = trace if trace.next_action is not None else None
        return False

    log_lines: list[str] = []

    def _on_episode(snap: dict[str, Any]) -> None:
        nonlocal best_rate, best_episode
        ep = int(snap["completed"])
        hist = snap["history"]
        if ep >= cfg.window:
            recent = hist[-cfg.window :]
            rate = sum(1 for r in recent if r.result.outcome == "goal") / cfg.window
            if rate > best_rate:
                best_rate = rate
                best_episode = ep
                _atomic_save_npz(
                    run_dir / "checkpoints" / "best.npz",
                    q=snap["q"],
                    visits=snap["visits"],
                )
        if ep % checkpoint_every == 0 or ep == cfg.training_episodes:
            _atomic_save_npz(
                run_dir / "checkpoints" / "last.npz",
                q=snap["q"],
                visits=snap["visits"],
                previous_q=snap["previous_q"],
            )
            meta_payload = {
                "schema_version": SCHEMA_VERSION,
                "completed": ep,
                "config": snap["config"],
                "seeds": snap["seeds"],
                "epsilon": snap["epsilon"],
                "policy_rng": _rng_state_to_json(snap["policy_rng"]),
                "env_rng": snap["env_rng"],
                "trace_done": snap["trace_done"],
                "trace_pair": captured_pair,
                "best_rolling_goal_rate": best_rate,
                "best_episode": best_episode,
            }
            _atomic_write_text(
                run_dir / "checkpoints" / "last_meta.json",
                json.dumps(meta_payload, ensure_ascii=False, indent=2),
            )
            hist_text = "\n".join(json.dumps(_serialize_row(r), ensure_ascii=False) for r in hist) + "\n"
            _atomic_write_text(run_dir / "metrics" / "history.jsonl", hist_text)
            diag_text = (
                "\n".join(json.dumps(_serialize_diag(d), ensure_ascii=False) for d in snap["diagnostics"]) + "\n"
                if snap["diagnostics"]
                else ""
            )
            _atomic_write_text(run_dir / "metrics" / "diagnostics.jsonl", diag_text)
            log_lines.append(
                f"ep={ep:5d} eps={snap['epsilon']:.4f} best_rate={max(best_rate, 0.0):.3f}@{best_episode}"
            )

    env = make_env(cfg)
    try:
        result = train_sarsa(
            env,
            cfg,
            seeds,
            trace_observer=_observe,
            episode_callback=_on_episode,
            resume_state=resume_state,
        )
    finally:
        env.close()

    _atomic_save_npz(
        run_dir / "metrics" / "q_table.npz",
        q_table=result.q_table,
        visits=result.q_diagnostics[-1].visits,
    )
    _atomic_write_text(
        run_dir / "metrics" / "trace.json",
        json.dumps(captured_pair, ensure_ascii=False, indent=2) + "\n",
    )
    _atomic_write_text(run_dir / "logs" / "training.log", "\n".join(log_lines) + "\n")

    artifact_specs = (
        ("metrics/history.jsonl", True),
        ("metrics/diagnostics.jsonl", True),
        ("metrics/q_table.npz", False),
        ("metrics/trace.json", True),
        ("checkpoints/last.npz", False),
    )
    checksums = {name: _sha256_normalized(run_dir / name, is_text) for name, is_text in artifact_specs}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "python": sys.version.split()[0],
        "run_key": asdict(result.run_key),
        "config": asdict(cfg),
        "seeds": asdict(seeds),
        "best_episode": best_episode,
        "best_rolling_goal_rate": best_rate,
        "checksums": checksums,
    }
    _atomic_write_text(
        run_dir / "metrics" / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    return run_dir


def load_sarsa_demo(
    run_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray, list[dict[str, Any]]]:
    """Load and validate a completed M04 SARSA demo run directory (LF/CRLF safe)."""
    root = Path(run_dir)
    manifest_path = root / "metrics" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("status") != "completed":
        raise ValueError("Invalid or incomplete SARSA demo manifest")

    for name, expected_hash in manifest["checksums"].items():
        target = root / name
        if not target.is_file():
            raise FileNotFoundError(f"Missing artifact: {name}")
        is_text = not name.endswith(".npz")
        actual = _sha256_normalized(target, is_text)
        if actual != expected_hash:
            raise ValueError(f"Artifact checksum mismatch: {name}")

    history = [
        json.loads(line)
        for line in (root / "metrics" / "history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(history) != int(manifest["config"]["training_episodes"]):
        raise ValueError("History length disagrees with training_episodes")
    diagnostics = [
        json.loads(line)
        for line in (root / "metrics" / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    q_data = np.load(root / "metrics" / "q_table.npz", allow_pickle=False)
    q_table = np.array(q_data["q_table"], dtype=np.float64, copy=True)
    trace_pair = json.loads((root / "metrics" / "trace.json").read_text(encoding="utf-8"))
    if len(trace_pair) != 2 or trace_pair[0]["next_action"] != trace_pair[1]["transition"]["action"]:
        raise ValueError("Invalid 2-step SARSA trace artifact")
    return manifest, history, diagnostics, q_table, trace_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M04 SARSA demo (20,000 episodes).")
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    run_dir = run_demo(training_episodes=args.episodes, resume_dir=args.resume)
    print(f"SARSA demo completed: {run_dir}")


if __name__ == "__main__":
    main()
