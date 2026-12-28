"""Integration checks for durable M03 episodes, recovery, and artifact boundaries."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from src.lab.lab_2.config.experiment_config import ExperimentConfig
from src.lab.lab_2.src.algorithms import q_learning_checkpoint as checkpoints
from src.lab.lab_2.src.algorithms.run_q_learning_demo import run_demo, load_demo


def small_config():
    return replace(ExperimentConfig(), training_episodes=25, window=5, diagnostic_interval=10,
                   evaluation_episodes=3, decays=(0.99,), base_seeds=(0,))


def equal_runs(left, right):
    a, ha, da, qa, ta = load_demo(left)
    b, hb, db, qb, tb = load_demo(right)
    assert ha == hb
    assert da == db
    np.testing.assert_array_equal(qa, qb)
    assert ta == tb
    for filename in ('last.npz', 'best.npz'):
        with np.load(left/'checkpoints'/filename, allow_pickle=False) as first:
            with np.load(right/'checkpoints'/filename, allow_pickle=False) as second:
                for key in ('q','visits','previous_q'):
                    np.testing.assert_array_equal(first[key], second[key])


@pytest.mark.parametrize('interruption', [0, 7, 10, 25])
def test_resume_matches_uninterrupted_real_frozenlake(tmp_path, interruption):
    config = small_config()
    full = run_demo(tmp_path/'full', config=config)
    def interrupt(episode):
        if episode == interruption:
            raise KeyboardInterrupt('simulated interruption')
    with pytest.raises(KeyboardInterrupt):
        run_demo(tmp_path/'split', config=config, episode_hook=interrupt)
    split = next((tmp_path/'split').iterdir())
    with np.load(split/'checkpoints/last.npz',allow_pickle=False) as data:
        assert json.loads(data['metadata'].item())['completed'] == interruption
    assert json.loads((split/'metrics/manifest.json').read_text())['status'] == 'partial'
    run_demo(resume=split)
    equal_runs(full,split)
    before=(split/'metrics/history.jsonl').read_bytes()
    run_demo(resume=split)
    assert (split/'metrics/history.jsonl').read_bytes() == before


def test_failed_checkpoint_commit_discards_uncommitted_journal_tail(tmp_path, monkeypatch):
    original = checkpoints.os.replace
    count=0
    def fail_commit(src,dst):
        nonlocal count
        if Path(dst).name == 'last.npz':
            count+=1
            if count==9:
                raise OSError('simulated atomic commit failure')
        return original(src,dst)
    with monkeypatch.context() as patch:
        patch.setattr(checkpoints.os,'replace',fail_commit)
        with pytest.raises(OSError,match='atomic commit'):
            run_demo(tmp_path/'split',config=small_config())
    split=next((tmp_path/'split').iterdir())
    run_demo(resume=split)
    full=run_demo(tmp_path/'full',config=small_config())
    equal_runs(full,split)


def test_resume_rejects_changed_runtime_identity(tmp_path):
    run=run_demo(tmp_path,config=small_config())
    path=run/'metrics/manifest.json'
    m=json.loads(path.read_text());m['identity']['runtime']['numpy']='different'
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='source/runtime'):
        run_demo(resume=run)


@pytest.mark.parametrize('problem', ['reordered','missing','epsilon','outcome','visits','delta','partial','checksum'])
def test_loader_rejects_invalid_artifacts(tmp_path,problem):
    import hashlib
    run=run_demo(tmp_path,config=small_config())
    mp=run/'metrics';manifest_path=mp/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    rows=[json.loads(s) for s in (mp/'history.jsonl').read_text().splitlines()]
    ds=json.loads((mp/'diagnostics.json').read_text())
    if problem=='reordered': rows[0],rows[-1]=rows[-1],rows[0]
    if problem=='missing': rows.pop()
    if problem=='epsilon': rows[0]['epsilon_used']=0.1
    if problem=='outcome': rows[0]['outcome']='goal' if rows[0]['outcome']!='goal' else 'hole'
    if problem=='visits': ds[-1]['visits'][0][0]+=1
    if problem=='delta': ds[-1]['max_abs_delta']=0.1234567
    if problem=='partial': manifest['status']='partial'
    (mp/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (mp/'diagnostics.json').write_text(json.dumps(ds))
    if problem!='checksum':
        manifest['checksums']={name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in manifest['checksums']}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError): load_demo(run)


def test_trace_provenance_and_resume_do_not_change_learning(tmp_path):
    from src.lab.lab_2.src.algorithms.q_learning import train_q_learning
    from src.lab.lab_2.config.experiment_config import build_seed_schedule
    from src.lab.lab_2.src.environments.factory import make_env
    from src.lab.lab_2.src.algorithms.q_learning_renderer import render_training_result
    config=replace(small_config(),training_episodes=400,window=10,diagnostic_interval=100)
    run=run_demo(tmp_path/'full',config=config)
    m,h,ds,q,trace=load_demo(run)
    assert trace is not None and trace['off_policy_example']
    row=trace['next_q_row']
    assert trace['actual_next_action_q']==row[trace['actual_next_action']]
    assert trace['bootstrap_value']==max(row)
    assert trace['actual_next_action_q']<trace['bootstrap_value']
    env=make_env(config)
    try:
        direct=train_q_learning(env,config,build_seed_schedule(0,config.evaluation_episodes))
    finally: env.close()
    np.testing.assert_array_equal(q,direct.q_table)
    assert [r.result.outcome for r in direct.history]==[r['outcome'] for r in h]
    def interrupt(episode):
        if episode==177: raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run_demo(tmp_path/'split',config=config,episode_hook=interrupt)
    split=next((tmp_path/'split').iterdir());run_demo(resume=split)
    equal_runs(run,split)
    html=render_training_result(m,h,ds,q,trace)
    assert 'Ví dụ off-policy quan sát được' in html
    assert 'Cặp được cập nhật trong khoảng' in html
    assert 'Goal trong khoảng' in html
    assert 'State đổi argmax' in html
    assert 'hội tụ hoặc policy tối ưu' in html


def test_episode_interrupted_during_step_resumes_from_last_boundary(tmp_path,monkeypatch):
    import gymnasium as gym
    from src.lab.lab_2.src.algorithms import run_q_learning_demo as runner
    original=runner.make_env
    class InterruptedLake(gym.Wrapper):
        def step(self,action):
            self.calls+=1
            if self.calls==20: raise KeyboardInterrupt('mid episode')
            return self.env.step(action)
    def create(config):
        env=InterruptedLake(original(config));env.calls=0;return env
    with monkeypatch.context() as patch:
        patch.setattr(runner,'make_env',create)
        with pytest.raises(KeyboardInterrupt): run_demo(tmp_path/'split',config=small_config())
    split=next((tmp_path/'split').iterdir())
    run_demo(resume=split)
    full=run_demo(tmp_path/'full',config=small_config())
    equal_runs(full,split)


def test_missing_run_instructions_escape_user_path():
    from src.lab.lab_2.src.algorithms.q_learning_renderer import render_run_instructions
    html=render_run_instructions('<script>alert(1)</script>')
    assert '<script>' not in html
    assert '&lt;script&gt;' in html
    assert 'run_q_learning_demo' in html


def test_short_run_still_matches_original_demo_history(tmp_path):
    original=Path(__file__).resolve().parents[4]/'experiments/runs/20261227_173019_822815_q_learning_d0999_seed0/metrics/history.jsonl'
    if not original.exists(): pytest.skip('Original local artifact is ignored by Git')
    cfg=replace(ExperimentConfig(),training_episodes=100,window=10,diagnostic_interval=50,decays=(0.999,),base_seeds=(0,))
    run=run_demo(tmp_path,config=cfg)
    _,h,*_=load_demo(run)
    first_hundred=[json.loads(line) for line in original.read_text().splitlines()[:100]]
    assert h==first_hundred


def test_best_checkpoint_recovers_if_write_fails_after_last_commit(tmp_path,monkeypatch):
    original=checkpoints.os.replace
    def fail_best(src,dst):
        if Path(dst).name=='best.npz': raise OSError('best commit failed')
        return original(src,dst)
    with monkeypatch.context() as patch:
        patch.setattr(checkpoints.os,'replace',fail_best)
        with pytest.raises(OSError,match='best commit'):
            run_demo(tmp_path/'split',config=small_config())
    split=next((tmp_path/'split').iterdir())
    run_demo(resume=split)
    full=run_demo(tmp_path/'full',config=small_config())
    equal_runs(full,split)
    registry=json.loads((split.parent/'registry.json').read_text())
    assert split.name in registry.values()


def test_second_writer_cannot_modify_run(tmp_path):
    run=run_demo(tmp_path,config=small_config())
    before=(run/'metrics/history.jsonl').read_bytes()
    with checkpoints.run_lock(run):
        with pytest.raises(ValueError,match='tiến trình khác'):
            run_demo(resume=run)
    assert (run/'metrics/history.jsonl').read_bytes()==before
