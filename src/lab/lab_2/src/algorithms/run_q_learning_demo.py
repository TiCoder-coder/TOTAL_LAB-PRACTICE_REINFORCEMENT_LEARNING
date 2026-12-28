"""User-run CLI and read-only artifact loader for the single-run M03 demo."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from ...config.experiment_config import ExperimentConfig, build_seed_schedule
from ..environments.factory import get_runtime_report, inspect_env, make_env
from .q_learning import train_q_learning
from .q_learning_checkpoint import EpisodeStore, atomic_write, json_ready, run_lock, write_json
from .q_learning_artifacts import validate_result as _validate_result


def _run_root() -> Path:
    return Path(__file__).resolve().parents[5] / "experiments" / "runs"


def _source_hashes():
    folder = Path(__file__).parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (folder/'q_learning.py', folder/'q_learning_checkpoint.py', folder/'q_learning_artifacts.py',
                      folder.parent/'contracts.py', folder.parent/'policies'/'epsilon_greedy.py',
                      folder.parent/'environments'/'factory.py', folder.parents[1]/'config'/'experiment_config.py', Path(__file__))}


def _config_from_dict(values):
    return ExperimentConfig(**{**values, 'decays':tuple(values['decays']), 'base_seeds':tuple(values['base_seeds'])})


def _publish_registry(run_dir, manifest):
    root=run_dir.parent
    with run_lock(root):
        path=root/'registry.json'
        registry=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        key=manifest['run_key']
        registry[f"{key['algorithm']}_{key['decay_id']}_seed{key['base_seed']}"]=run_dir.name
        write_json(path,registry)


def run_demo(output_root: Path | None = None, *, resume: Path | None = None,
             config: ExperimentConfig | None = None, episode_hook=None) -> Path:
    """Run a demo; optional config/hook support short interruption verification.

    CLI always uses the approved 20,000-episode config. Hooks run after a durable
    episode commit, so a raised exception simulates interruption at that boundary.
    """
    if resume is not None:
        run_dir = Path(resume).resolve()
        manifest_path = run_dir/'metrics'/'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema_version') != 'm03-demo-v2':
            raise ValueError('Run cũ không có checkpoint resume; hãy tạo run mới')
        saved_config = _config_from_dict(manifest['config'])
        if config is not None and config != saved_config:
            raise ValueError('Không được đổi config khi resume')
        config = saved_config
    else:
        config = config or replace(ExperimentConfig(), decays=(0.999,), base_seeds=(0,))
        root = _run_root() if output_root is None else Path(output_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        run_dir = root / f'{timestamp}_q_learning_demo'
        run_dir.mkdir(exist_ok=False)
    if len(config.decays) != 1 or len(config.base_seeds) != 1:
        raise ValueError('Demo requires one decay and one seed')
    seeds = build_seed_schedule(config.base_seeds[0], config.evaluation_episodes)
    with run_lock(run_dir):
        env = make_env(config)
        store = None
        try:
            environment = inspect_env(env)
            runtime = get_runtime_report()
            identity = json_ready(dict(config=asdict(config), seeds=asdict(seeds), environment=asdict(environment),
                                       runtime={k:runtime[k] for k in ('python','numpy','gymnasium')},
                                       source_hashes=_source_hashes()))
            if resume is not None and manifest['identity'] != identity:
                raise ValueError('Run khác source/runtime/config; từ chối resume')
            store = EpisodeStore(run_dir, identity)
            manifest_path = store.metrics/'manifest.json'
            if resume is not None and manifest['status'] == 'complete':
                load_demo(run_dir)
                _publish_registry(run_dir, manifest)
                print(f'Run đã hoàn tất: {run_dir}', flush=True)
                return run_dir
            state = store.restore() if resume is not None else None
            if resume is None:
                try:
                    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=Path(__file__).resolve().parents[5], text=True).strip()
                except (OSError,subprocess.CalledProcessError):
                    revision = 'unknown'
                manifest = dict(schema_version='m03-demo-v2', run_id=run_dir.name,
                                run_key=dict(algorithm='q_learning', decay_id=format(config.decays[0],'.15g'), base_seed=seeds.base_seed),
                                config=asdict(config), seeds=asdict(seeds), environment=asdict(environment), runtime=runtime,
                                source_revision=revision, identity=identity,
                                started_at=datetime.now(timezone.utc).isoformat(), completed_episodes=0,
                                outputs=['metrics/history.jsonl','metrics/diagnostics.jsonl','metrics/diagnostics.json',
                                         'metrics/q_table.npz','metrics/trace.json','checkpoints/last.npz',
                                         'checkpoints/best.npz','logs/training.log'], status='partial')
                write_json(manifest_path, manifest)
            print(f'Run directory: {run_dir}', flush=True)
            def commit(state):
                store.save(state)
                if episode_hook is not None:
                    episode_hook(state['completed'])
            result = train_q_learning(env, config, seeds, episode_callback=commit, resume_state=state)
            diagnostics = [asdict(d) for d in result.q_diagnostics]
            write_json(store.metrics/'diagnostics.json', diagnostics)
            atomic_write(store.metrics/'q_table.npz', lambda stream: np.savez_compressed(stream, q_table=result.q_table))
            write_json(store.metrics/'trace.json', store.evidence)
            manifest.update(completed_episodes=len(result.history),
                            trace_is_off_policy_example=bool(store.evidence and store.evidence['off_policy_example']),
                            best_metric='rolling training goal rate (not greedy evaluation)',
                            best_score=store.best_score, best_episode=store.best_episode,
                            finished_at=datetime.now(timezone.utc).isoformat(), status='complete')
            manifest['checksums'] = {name:hashlib.sha256((run_dir/name).read_bytes()).hexdigest()
                                     for name in manifest['outputs'] if not name.startswith('logs/')}
            # Validate the final data before publishing the complete manifest.
            _validate_result(manifest, [json.loads(line) for line in store.history.read_text().splitlines()],
                             json_ready(diagnostics), result.q_table, store.evidence)
            write_json(manifest_path, manifest)
            _publish_registry(run_dir, manifest)
            return run_dir
        finally:
            if store is not None:
                store.close()
            env.close()


def load_demo(run_dir: Path) -> tuple[dict, list[dict], list[dict], np.ndarray, dict | None]:
    """Read a completed run without creating or modifying any artifact."""
    metrics = Path(run_dir) / "metrics"
    manifest = json.loads((metrics / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") not in ("m03-demo-v1", "m03-demo-v2") or manifest.get("status") != "complete":
        raise ValueError("Run M03 chưa hoàn tất hoặc không đúng định dạng")
    with (metrics / "history.jsonl").open(encoding="utf-8") as stream:
        history = [json.loads(line) for line in stream]
    diagnostics = json.loads((metrics / "diagnostics.json").read_text(encoding="utf-8"))
    trace_path = metrics / "trace.json"
    demo_trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
    with np.load(metrics / "q_table.npz", allow_pickle=False) as data:
        q_table = data["q_table"].copy()
    if manifest['schema_version']=='m03-demo-v2':
        required = {'metrics/history.jsonl','metrics/diagnostics.jsonl','metrics/diagnostics.json',
                    'metrics/q_table.npz','metrics/trace.json','checkpoints/last.npz','checkpoints/best.npz','logs/training.log'}
        if set(manifest['outputs'])!=required or set(manifest.get('checksums',{}))!=required-{'logs/training.log'}:
            raise ValueError('Manifest thiếu outputs/checksums bắt buộc')
        for name in manifest['outputs']:
            path=(Path(run_dir)/name).resolve()
            if not path.is_relative_to(Path(run_dir).resolve()) or not path.is_file():
                raise ValueError(f'Artifact thiếu hoặc sai đường dẫn: {name}')
            if name in manifest.get('checksums', {}) and hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['checksums'][name]:
                raise ValueError(f'Artifact checksum sai: {name}')
        journal = [json.loads(line) for line in (metrics/'diagnostics.jsonl').read_text(encoding='utf-8').splitlines()]
        if journal != diagnostics:
            raise ValueError('Diagnostics journal khác snapshot export')
    _validate_result(manifest, history, diagnostics, q_table, demo_trace)
    return manifest, history, diagnostics, q_table, demo_trace


def main() -> None:
    parser = argparse.ArgumentParser(description='Demo Q-learning M03: checkpoint sau mỗi episode')
    parser.add_argument('--resume', type=Path, help='Tiếp tục run từ checkpoints/last.npz')
    args = parser.parse_args()
    print(run_demo(resume=args.resume))


if __name__ == '__main__':
    main()
