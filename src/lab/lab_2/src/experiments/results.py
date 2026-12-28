"""Per-key storage and atomic session manifests for M05."""

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from importlib.metadata import version

import numpy as np

from ...config.experiment_config import ExperimentConfig, build_seed_schedule
from ..contracts import (EpisodeResult, EvaluationRow, QDiagnostic, RunKey,
                         RunManifest, TrainingResult, TrainingRow)
from ..environments.factory import get_runtime_report, inspect_env, make_env
from .history import validate_history

ROOT = Path(__file__).resolve().parents[5]
FILES = ("q_table.npz", "history.jsonl", "diagnostics.jsonl", "evaluation.jsonl")


@dataclass(frozen=True)
class Session(RunManifest):
    directory: Path


def grid(config):
    keys = tuple(RunKey(algorithm, format(decay, ".15g"), seed)
                 for algorithm in ("q_learning", "sarsa")
                 for decay in config.decays for seed in config.base_seeds)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate RunKey")
    return keys


def project(config, key):
    decay, = (d for d in config.decays if format(d, ".15g") == key.decay_id)
    return replace(config, decays=(decay,), base_seeds=(key.base_seed,))


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _session(directory, config, revision, tree_state, runtime):
    env = make_env(config)
    try:
        info = inspect_env(env)
    finally:
        env.close()
    schedules = {s: build_seed_schedule(s, config.evaluation_episodes) for s in config.base_seeds}
    return Session("m05-v1", revision, tree_state, runtime, config, info, schedules,
                   {}, grid(config), "partial", directory)


def new_session(directory, config):
    runtime = get_runtime_report()
    runtime.update(rich=version("rich"), policy_rng="RandomState/MT19937")
    # A dirty tree can change without changing the output of git status.
    source = hashlib.sha256()
    lab = Path(__file__).resolve().parents[2]
    for path in sorted([*lab.joinpath("config").glob("*.py"), *lab.joinpath("src").rglob("*.py")]):
        source.update(path.relative_to(lab).as_posix().encode())
        source.update(hashlib.sha256(path.read_bytes()).digest())
    runtime["source_sha256"] = source.hexdigest()
    state = _git("status", "--porcelain", "--", "src/lab/lab_2", ".gitattributes")
    return _session(directory, config, _git("rev-parse", "HEAD"), state or "clean", runtime)


def _dump(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _header(session):
    return dict(schema_version=session.schema_version, source_revision=session.source_revision,
                working_tree_state=session.working_tree_state, runtime_versions=session.runtime_versions,
                config=asdict(session.config), environment=asdict(session.environment),
                seed_schedules={str(s): asdict(v) for s, v in session.seed_schedules.items()},
                run_keys=[asdict(k) for k in session.run_keys])


def publish(session, failure=None):
    entries = [{"key": asdict(k), "files": session.artifacts[k]}
               for k in session.run_keys if k in session.artifacts]
    data = dict(_header(session), artifacts=entries, status=session.status, failure=failure)
    temp = session.directory / "manifest.tmp"
    temp.write_bytes((_dump(data) + "\n").encode())
    temp.replace(session.directory / "manifest.json")


def _folder(key):
    return Path("runs", key.algorithm, "decay_" + key.decay_id, f"seed_{key.base_seed}")


def _metadata(directory, key):
    fields = {}
    for name in FILES:
        path = _folder(key) / name
        data = (directory / path).read_bytes()
        fields[name] = path.as_posix()
        fields[name + ".bytes"] = str(len(data))
        fields[name + ".sha256"] = hashlib.sha256(data).hexdigest()
    return fields


def _write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(_dump(row) + "\n")


def save_run(directory, run, rows):
    folder = directory / _folder(run.run_key)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / FILES[0], q_table=run.q_table)
    _write_rows(folder / FILES[1], (dict(asdict(r.result), epsilon_used=r.epsilon_used)
                                    for r in run.history))
    _write_rows(folder / FILES[2], (dict(asdict(d), q_snapshot=d.q_snapshot.tolist(),
                                         visits=d.visits.tolist()) for d in run.q_diagnostics))
    _write_rows(folder / FILES[3], (asdict(r) for r in rows))
    return _metadata(directory, run.run_key)


def validate_rows(key, seeds, rows):
    if len(rows) != len(seeds.eval_env_seeds):
        raise ValueError(f"evaluation length mismatch: {key}")
    for i, row in enumerate(rows, 1):
        if (row.run_key != key or row.eval_index != i or row.result.episode != i
                or row.env_seed != seeds.eval_env_seeds[i-1]
                or row.policy_seed != seeds.eval_policy_seeds[i-1]):
            raise ValueError(f"evaluation seed or index mismatch: {key}, episode {i}")


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def read_key(session, key):
    if _metadata(session.directory, key) != session.artifacts[key]:
        raise ValueError(f"artifact checksum or size mismatch: {key}")
    folder = session.directory / _folder(key)
    cfg = project(session.config, key)
    seeds = session.seed_schedules[key.base_seed]
    with np.load(folder / FILES[0], allow_pickle=False) as archive:
        q = archive["q_table"]
    if q.shape != (session.environment.n_states, session.environment.n_actions) or q.dtype != np.float64:
        raise ValueError("invalid saved Q")
    history = []
    for item in _rows(folder / FILES[1]):
        eps = item.pop("epsilon_used")
        history.append(TrainingRow(key, EpisodeResult(**item), eps))
    if len(history) != cfg.training_episodes:
        raise ValueError("incomplete history")
    diagnostics = []
    for item in _rows(folder / FILES[2]):
        for field in ("q_snapshot", "visits"):
            item[field] = np.asarray(item[field])
        diagnostics.append(QDiagnostic(**item))
    expected = [*range(cfg.diagnostic_interval, cfg.training_episodes, cfg.diagnostic_interval),
                cfg.training_episodes]
    if [d.episode for d in diagnostics] != expected or any(d.q_snapshot.shape != q.shape for d in diagnostics):
        raise ValueError("diagnostic milestones or shapes disagree")
    run = TrainingResult(key, cfg, seeds, q, validate_history(history, key), tuple(diagnostics))
    rows = tuple(EvaluationRow(RunKey(**v["run_key"]), v["eval_index"], v["env_seed"],
                               v["policy_seed"], EpisodeResult(**v["result"]))
                 for v in _rows(folder / FILES[3]))
    validate_rows(key, seeds, rows)
    return run, rows


def _restore(directory, resume_config=None):
    data = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    values = data["config"]
    cfg = ExperimentConfig(**dict(values, base_seeds=tuple(values["base_seeds"]),
                                  decays=tuple(values["decays"])))
    if resume_config is None:
        if data["status"] != "complete" or data["failure"] is not None:
            raise ValueError("report requires a complete session")
        # Reading a completed run uses its recorded provenance, even in a source archive.
        recorded = _session(directory, cfg, data["source_revision"],
                            data["working_tree_state"], data["runtime_versions"])
        session = replace(recorded, status="complete")
    elif data["status"] != "partial" or cfg != resume_config:
        raise ValueError("resume requires a matching partial session")
    else:
        session = new_session(directory, cfg)
    for field, expected in json.loads(_dump(_header(session))).items():
        actual = data[field]
        if field == "runtime_versions" and resume_config is not None:
            # A fresh temporary uv environment has a different executable path.
            actual = {k: v for k, v in actual.items() if k != "executable"}
            expected.pop("executable", None)
        if actual != expected:
            raise ValueError(f"manifest mismatch: {field}")
    seen = set()
    for entry in data["artifacts"]:
        key = RunKey(**entry["key"])
        if key in seen or key not in session.run_keys:
            raise ValueError("duplicate or unexpected artifact key")
        seen.add(key)
        session.artifacts[key] = entry["files"]
        try:
            read_key(session, key)
        except (OSError, ValueError, KeyError, TypeError):
            if resume_config is None:
                raise
            del session.artifacts[key]
    if resume_config is None and seen != set(session.run_keys):
        raise ValueError("incomplete grid")
    return session


def resume_partial(directory, config):
    return _restore(Path(directory), config)


def read_manifest(run_path):
    return _restore(Path(run_path))


def check_replay_runtime(recorded, current):
    """Require the recorded simulation stack and Python minor series for replay."""
    mismatches = []
    for name in ("python", "gymnasium", "numpy", "matplotlib", "ipykernel"):
        expected = recorded[name]
        actual = current.get(name)
        if not expected or not actual:
            raise RuntimeError(f"Thiếu thông tin phiên bản {name}")
        if name == "python" and expected.split(".")[:2] == actual.split(".")[:2]:
            continue
        if actual != expected:
            mismatches.append(f"{name} {actual} (E01: {expected})")
    if mismatches:
        raise RuntimeError("Chọn kernel Lab 2 theo Phụ lục A. Phiên bản không khớp: "
                           + ", ".join(mismatches))
    if recorded["python"] != current["python"]:
        return (f"Python {current['python']} khác bản vá dùng khi training "
                f"({recorded['python']}). Dùng đúng phiên bản gốc để tái hiện E01.")
    return None


def _verified(manifest):
    if manifest.status != "complete" or set(manifest.artifacts) != set(manifest.run_keys):
        raise ValueError("incomplete session")
    return manifest.run_keys


def load_runs(manifest, algorithm):
    if algorithm not in ("q_learning", "sarsa"):
        raise ValueError("unknown algorithm")
    return tuple(read_key(manifest, k)[0] for k in _verified(manifest) if k.algorithm == algorithm)


def load_evaluation(manifest):
    return tuple(row for k in _verified(manifest) for row in read_key(manifest, k)[1])
