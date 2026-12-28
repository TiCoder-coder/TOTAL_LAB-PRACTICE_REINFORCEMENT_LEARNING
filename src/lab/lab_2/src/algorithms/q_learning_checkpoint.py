"""Episode-boundary NPZ checkpoints and transactional journals for M03."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import tempfile

import numpy as np

from ..contracts import EpisodeResult, QDiagnostic, RunKey, TrainingRow


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(v) for v in value]
    return value


def json_bytes(value):
    return (json.dumps(json_ready(value), ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n').encode()


def atomic_write(path: Path, write):
    """Flush a sibling temporary file before replacing the visible artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(Path(path), lambda stream: stream.write(json_bytes(value)))


@contextmanager
def run_lock(run_dir):
    """Use an OS lock, automatically released even if the process is killed."""
    with (Path(run_dir) / '.writer.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if stream.tell() == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError('Run đang được một tiến trình khác ghi') from exc
            try:
                yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError('Run đang được một tiến trình khác ghi') from exc
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


class EpisodeStore:
    """Commit flushed journal offsets and all training state in one last.npz."""
    def __init__(self, run_dir, identity):
        self.run_dir = Path(run_dir)
        self.identity = identity
        self.metrics = self.run_dir / 'metrics'
        self.checkpoints = self.run_dir / 'checkpoints'
        for folder in (self.metrics, self.checkpoints, self.run_dir / 'logs'):
            folder.mkdir(exist_ok=True)
        self.history = self.metrics / 'history.jsonl'
        self.diagnostics = self.metrics / 'diagnostics.jsonl'
        self.history.touch(exist_ok=True)
        self.diagnostics.touch(exist_ok=True)
        self.hashes = {p.name: hashlib.sha256() for p in (self.history, self.diagnostics)}
        self.best_score = -1.0
        self.best_episode = 0
        self.evidence = None
        self.logger = logging.getLogger(f'm03.{self.run_dir.resolve()}')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = RotatingFileHandler(self.run_dir / 'logs' / 'training.log', maxBytes=20*1024*1024, backupCount=3, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        handler.namer = lambda name: name + '.gz'
        def rotate(source, dest):
            with open(source, 'rb') as inp, gzip.open(dest, 'wb') as out:
                out.write(inp.read())
            os.remove(source)
        handler.rotator = rotate
        self.logger.addHandler(handler)
        self.handler = handler

    def close(self):
        self.logger.removeHandler(self.handler)
        self.handler.close()

    def _append(self, path, record):
        data = json_bytes(record)
        with path.open('ab') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        self.hashes[path.name].update(data)

    def save(self, state):
        episode = state['completed']
        if episode:
            row = state['history'][-1]
            self._append(self.history, {**asdict(row.result), 'epsilon_used': row.epsilon_used})
            if state['diagnostics'] and state['diagnostics'][-1].episode == episode:
                self._append(self.diagnostics, asdict(state['diagnostics'][-1]))
        window = state['config']['window']
        improved = False
        if episode >= window:
            score = sum(r.result.outcome == 'goal' for r in state['history'][-window:]) / window
            if score > self.best_score:
                self.best_score, self.best_episode, improved = score, episode, True
        meta = {k: v for k, v in state.items() if k not in ('q', 'visits', 'previous_q', 'history', 'diagnostics')}
        meta.update(schema='m03-checkpoint-v1', identity=self.identity,
                    history_bytes=self.history.stat().st_size, diagnostics_bytes=self.diagnostics.stat().st_size,
                    journal_hashes={k:v.hexdigest() for k,v in self.hashes.items()},
                    best_score=self.best_score, best_episode=self.best_episode,
                    timestamp=datetime.now(timezone.utc).isoformat())
        def write(stream):
            np.savez_compressed(stream, metadata=np.array(json_bytes(meta).decode()),
                                q=state['q'], visits=state['visits'], previous_q=state['previous_q'])
        atomic_write(self.checkpoints / 'last.npz', write)
        if improved or not (self.checkpoints / 'best.npz').exists():
            atomic_write(self.checkpoints / 'best.npz', write)
        self.evidence = state['evidence']
        self.logger.info('committed episode=%d steps=%d epsilon_next=%.8f', episode, int(state['visits'].sum()), state['epsilon'])
        if episode and (episode % state['config']['diagnostic_interval'] == 0 or episode == state['config']['training_episodes']):
            print(f'Episode {episode}/{state["config"]["training_episodes"]} · checkpoint saved', flush=True)

    def restore(self):
        with np.load(self.checkpoints / 'last.npz', allow_pickle=False) as data:
            state = json.loads(str(data['metadata'].item()))
            for key in ('q', 'visits', 'previous_q'):
                state[key] = data[key].copy()
        if state.get('schema') != 'm03-checkpoint-v1' or state.get('identity') != json_ready(self.identity):
            raise ValueError('Checkpoint khác config, seed, môi trường, runtime hoặc source')
        blobs = []
        for path, size_key in ((self.history, 'history_bytes'), (self.diagnostics, 'diagnostics_bytes')):
            size = state[size_key]
            with path.open('rb') as stream:
                blob = stream.read(size)
            if len(blob) != size or hashlib.sha256(blob).hexdigest() != state['journal_hashes'][path.name]:
                raise ValueError(f'Journal thiếu hoặc thay đổi: {path}')
            blobs.append(blob)
        key = RunKey('q_learning', format(state['config']['decays'][0], '.15g'), state['seeds']['base_seed'])
        rows = [json.loads(line) for line in blobs[0].splitlines()]
        state['history'] = [TrainingRow(key, EpisodeResult(**{k:v for k,v in r.items() if k!='epsilon_used'}), r['epsilon_used']) for r in rows]
        state['diagnostics'] = []
        for line in blobs[1].splitlines():
            d = json.loads(line)
            d['q_snapshot'] = np.asarray(d['q_snapshot'], dtype=np.float64)
            d['visits'] = np.asarray(d['visits'], dtype=np.int64)
            state['diagnostics'].append(QDiagnostic(**d))
        for cfg_key in ('decays','base_seeds'):
            state['config'][cfg_key] = tuple(state['config'][cfg_key])
        for seed_key in ('eval_env_seeds','eval_policy_seeds'):
            state['seeds'][seed_key] = tuple(state['seeds'][seed_key])
        pr = state['policy_rng']
        state['policy_rng'] = (pr[0], np.asarray(pr[1],dtype=np.uint32), pr[2], pr[3], pr[4])
        if len(state['history']) != state['completed'] or not np.isfinite(state['q']).all():
            raise ValueError('Checkpoint có history hoặc Q không hợp lệ')
        epsilon = state['config']['epsilon_start']
        for index, row in enumerate(state['history'],1):
            if row.result.episode != index or row.epsilon_used != epsilon:
                raise ValueError('Checkpoint có thứ tự episode hoặc epsilon sai')
            epsilon = max(state['config']['epsilon_floor'], epsilon*state['config']['decays'][0])
        if epsilon != state['epsilon'] or int(state['visits'].sum()) != sum(r.result.steps for r in state['history']):
            raise ValueError('Checkpoint epsilon/visits khác history')
        expected_milestones = list(range(state['config']['diagnostic_interval'], state['completed']+1,
                                         state['config']['diagnostic_interval']))
        if state['completed']==state['config']['training_episodes'] and state['completed'] not in expected_milestones:
            expected_milestones.append(state['completed'])
        if [d.episode for d in state['diagnostics']] != expected_milestones:
            raise ValueError('Checkpoint diagnostics sai mốc')
        expected_previous = state['diagnostics'][-1].q_snapshot if state['diagnostics'] else np.zeros_like(state['q'])
        if not np.array_equal(state['previous_q'],expected_previous):
            raise ValueError('Checkpoint mất snapshot tham chiếu K10')
        # A crash after committing last.npz can precede the matching best.npz write.
        if state['best_episode']==state['completed']:
            last_bytes=(self.checkpoints/'last.npz').read_bytes()
            atomic_write(self.checkpoints/'best.npz',lambda stream: stream.write(last_bytes))
        for path, blob in zip((self.history,self.diagnostics), blobs):
            with path.open('r+b') as stream:
                stream.truncate(len(blob)); stream.flush(); os.fsync(stream.fileno())
            self.hashes[path.name].update(blob)
        self.best_score, self.best_episode = state['best_score'], state['best_episode']
        self.evidence = state['evidence']
        self.logger.info('resume after episode=%d',state['completed'])
        return state
