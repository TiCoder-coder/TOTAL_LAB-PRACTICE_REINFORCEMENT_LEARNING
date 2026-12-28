"""Unit tests for on-policy SARSA (M04: TC14-TC20, TC25)."""

from dataclasses import replace

import numpy as np
import pytest
from gymnasium.spaces import Discrete

from src.lab.lab_2.config.experiment_config import ExperimentConfig, build_seed_schedule
from src.lab.lab_2.src.algorithms import sarsa
from src.lab.lab_2.src.algorithms.sarsa import _update_sarsa, train_sarsa
from src.lab.lab_2.src.contracts import Transition


def demo_config(**changes) -> ExperimentConfig:
    base = ExperimentConfig(
        decays=(1.0,),
        base_seeds=(0,),
        training_episodes=5,
        evaluation_episodes=2,
        window=2,
        diagnostic_interval=2,
        epsilon_start=0.0,
        epsilon_floor=0.0,
    )
    return replace(base, **changes)


def test_tc14_v04_exploratory_next_action():
    q = np.zeros((16, 4), dtype=np.float64)
    q[14, 2] = 0.2
    q[10] = [0.1, 0.2, 0.8, 0.3]
    before = q.copy()
    transition = Transition(14, 2, 0.0, 10, False, False)

    trace = _update_sarsa(q, transition, next_action=1, alpha=0.5, gamma=0.9, bootstrap_on_timeout=True)

    assert trace.next_action == 1
    assert trace.bootstrap_value == pytest.approx(0.2)
    assert trace.target == pytest.approx(0.18)
    assert trace.td_error == pytest.approx(-0.02)
    assert trace.new_q == pytest.approx(0.19)
    before[14, 2] = 0.19
    np.testing.assert_array_equal(q, before)


def test_tc15_v04_greedy_next_action_matches_v03():
    q = np.zeros((16, 4), dtype=np.float64)
    q[14, 2] = 0.2
    q[10] = [0.1, 0.2, 0.8, 0.3]
    before = q.copy()
    transition = Transition(14, 2, 0.0, 10, False, False)

    trace = _update_sarsa(q, transition, next_action=2, alpha=0.5, gamma=0.9, bootstrap_on_timeout=True)

    assert trace.next_action == 2
    assert trace.bootstrap_value == pytest.approx(0.8)
    assert trace.target == pytest.approx(0.72)
    assert trace.td_error == pytest.approx(0.52)
    assert trace.new_q == pytest.approx(0.46)
    before[14, 2] = 0.46
    np.testing.assert_array_equal(q, before)


class ScriptedEnv:
    observation_space = Discrete(4)
    action_space = Discrete(4)

    def __init__(self, episodes):
        self._episodes = episodes
        self._ep_idx = -1
        self._step_idx = 0
        self.reset_seeds = []
        self.executed_actions = []
        self.closed = False

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self._ep_idx += 1
        self._step_idx = 0
        return self._episodes[self._ep_idx][0], {}

    def step(self, action):
        self.executed_actions.append(action)
        steps = self._episodes[self._ep_idx][1]
        out = steps[self._step_idx]
        self._step_idx += 1
        return out

    def close(self):
        self.closed = True


def test_tc16_reuses_next_action_without_reselecting(monkeypatch):
    queue = [0, 2, 1]
    policy_calls = []

    def fake_choose_action(q, state, epsilon, rng):
        chosen = queue.pop(0)
        policy_calls.append((state, chosen))
        return chosen

    monkeypatch.setattr(sarsa, "choose_action", fake_choose_action)
    env = ScriptedEnv([
        (0, [(1, 0.0, False, False, {}), (2, 1.0, True, False, {})]),
    ])
    config = demo_config(training_episodes=1, window=1, diagnostic_interval=1)
    traces = []

    def observe(trace):
        traces.append(trace)
        return False

    train_sarsa(env, config, build_seed_schedule(0, 2), trace_observer=observe)

    assert env.executed_actions == [0, 2]
    assert len(policy_calls) == 2
    assert queue == [1]
    assert traces[0].next_action == 2
    assert traces[1].transition.action == 2
    assert traces[1].next_action is None


def test_tc16_self_loop_selects_next_action_before_writing_q(monkeypatch):
    seen_q_during_select = []
    actions = [0, 1]

    def fake_choose_action(q, state, epsilon, rng):
        seen_q_during_select.append(q[state].copy())
        return actions.pop(0)

    monkeypatch.setattr(sarsa, "choose_action", fake_choose_action)
    env = ScriptedEnv([
        (0, [(0, 1.0, False, False, {}), (1, 0.0, True, False, {})]),
    ])
    config = demo_config(training_episodes=1, window=1, diagnostic_interval=1, alpha=0.5, gamma=0.9)

    train_sarsa(env, config, build_seed_schedule(0, 2))

    assert len(seen_q_during_select) == 2
    np.testing.assert_array_equal(seen_q_during_select[1], np.zeros(4, dtype=np.float64))


def test_tc17_fresh_initial_action_after_each_reset(monkeypatch):
    queue = [3, 1]
    policy_calls = []

    def fake_choose_action(q, state, epsilon, rng):
        chosen = queue.pop(0)
        policy_calls.append((state, chosen))
        return chosen

    monkeypatch.setattr(sarsa, "choose_action", fake_choose_action)
    env = ScriptedEnv([
        (0, [(1, 1.0, True, False, {})]),
        (0, [(2, 0.0, True, False, {})]),
    ])
    config = demo_config(training_episodes=2, window=2, diagnostic_interval=1)

    result = train_sarsa(env, config, build_seed_schedule(0, 2))

    assert env.executed_actions == [3, 1]
    assert len(policy_calls) == 2
    assert [row.result.outcome for row in result.history] == ["goal", "hole"]
    assert not env.closed


@pytest.mark.parametrize("truncated", [False, True])
def test_tc18_goal_termination_ignores_next_q(truncated):
    q = np.zeros((2, 4), dtype=np.float64)
    q[0, 1] = 0.2
    q[1] = [100.0, 200.0, 300.0, 400.0]

    trace = _update_sarsa(q, Transition(0, 1, 1.0, 1, True, truncated), None, 0.5, 0.9, True)

    assert trace.next_action is None
    assert trace.bootstrap_value == 0.0
    assert trace.target == pytest.approx(1.0)
    assert q[0, 1] == pytest.approx(0.6)


@pytest.mark.parametrize("truncated", [False, True])
def test_tc19_hole_termination_ignores_next_q(truncated):
    q = np.zeros((2, 4), dtype=np.float64)
    q[0, 1] = 0.2
    q[1] = [100.0, 200.0, 300.0, 400.0]

    trace = _update_sarsa(q, Transition(0, 1, 0.0, 1, True, truncated), None, 0.5, 0.9, True)

    assert trace.next_action is None
    assert trace.bootstrap_value == 0.0
    assert trace.target == pytest.approx(0.0)
    assert q[0, 1] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("bootstrap", "next_action", "expected_target", "expected_q"),
    [
        (True, 1, 0.18, 0.19),
        (True, 2, 0.72, 0.46),
        (False, None, 0.0, 0.1),
    ],
)
def test_tc20_pure_timeout_update_rules(bootstrap, next_action, expected_target, expected_q):
    q = np.zeros((2, 4), dtype=np.float64)
    q[0, 1] = 0.2
    q[1] = [0.1, 0.2, 0.8, 0.3]

    trace = _update_sarsa(q, Transition(0, 1, 0.0, 1, False, True), next_action, 0.5, 0.9, bootstrap)

    assert trace.target == pytest.approx(expected_target)
    assert q[0, 1] == pytest.approx(expected_q)
    assert trace.next_action == (next_action if bootstrap else None)


@pytest.mark.parametrize(("bootstrap", "expected_calls"), [(True, 2), (False, 1)])
def test_tc20_pure_timeout_action_call_count_and_no_extra_step(monkeypatch, bootstrap, expected_calls):
    calls = []

    def fake_choose_action(q, state, epsilon, rng):
        calls.append(state)
        return 1

    monkeypatch.setattr(sarsa, "choose_action", fake_choose_action)
    env = ScriptedEnv([(0, [(1, 0.0, False, True, {})])])
    config = demo_config(
        training_episodes=1,
        window=1,
        diagnostic_interval=1,
        bootstrap_on_timeout=bootstrap,
    )

    result = train_sarsa(env, config, build_seed_schedule(0, 2))

    assert len(env.executed_actions) == 1
    assert len(calls) == expected_calls
    assert result.history[0].result.outcome == "timeout"


def test_tc25_reproducibility_and_diagnostic_milestones():
    config = demo_config(
        training_episodes=5,
        window=2,
        diagnostic_interval=2,
        decays=(0.8,),
        epsilon_start=1.0,
        epsilon_floor=0.1,
    )
    seeds = build_seed_schedule(0, 2)

    def make_env():
        return ScriptedEnv([
            (0, [(1, 0.0, False, False, {}), (2, 1.0, True, False, {})]),
            (0, [(3, 0.0, True, False, {})]),
            (0, [(1, 0.0, False, True, {})]),
            (0, [(2, 1.0, True, False, {})]),
            (0, [(3, 0.0, True, False, {})]),
        ])

    first = train_sarsa(make_env(), config, seeds)
    second = train_sarsa(make_env(), config, seeds)

    assert first.run_key.algorithm == "sarsa"
    assert first.history == second.history
    assert [d.episode for d in first.q_diagnostics] == [2, 4, 5]
    np.testing.assert_array_equal(first.q_table, second.q_table)
    np.testing.assert_array_equal(first.q_diagnostics[-1].q_snapshot, first.q_table)
    for left, right in zip(first.q_diagnostics, second.q_diagnostics):
        np.testing.assert_array_equal(left.q_snapshot, right.q_snapshot)
        np.testing.assert_array_equal(left.visits, right.visits)
    assert int(first.q_diagnostics[-1].visits.sum()) == sum(r.result.steps for r in first.history)


def test_validation_rejects_bad_inputs_without_mutating_q():
    q = np.zeros((2, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        _update_sarsa(q, Transition(0, 4, 0.0, 1, False, False), 1, 0.5, 0.9, True)
    with pytest.raises(ValueError):
        _update_sarsa(q, Transition(0, 1, 0.0, 1, False, False), None, 0.5, 0.9, True)
    with pytest.raises(ValueError):
        _update_sarsa(q, Transition(0, 1, 1.0, 1, True, False), 0, 0.5, 0.9, True)
    assert np.all(q == 0.0)

    seeds = build_seed_schedule(0, 2)
    env = ScriptedEnv([(0, [(1, 1.0, True, False, {})])])
    with pytest.raises(ValueError, match="one decay"):
        train_sarsa(env, ExperimentConfig(), seeds)
    with pytest.raises(ValueError, match="matching base seed"):
        train_sarsa(env, demo_config(base_seeds=(1,)), seeds)


def test_sarsa_demo_artifact_save_load_and_resume_consistency(tmp_path):
    from src.lab.lab_2.src.algorithms.run_sarsa_demo import load_sarsa_demo, run_demo
    from src.lab.lab_2.src.algorithms.sarsa_renderer import render_sarsa_training, render_sarsa_update

    full_dir = run_demo(tmp_path / "full", training_episodes=40, checkpoint_every=20)
    manifest, history, diagnostics, q_full, trace_pair = load_sarsa_demo(full_dir)

    assert manifest["status"] == "completed"
    assert len(history) == 40
    assert len(trace_pair) == 2
    assert trace_pair[0]["next_action"] == trace_pair[1]["transition"]["action"]

    # Verify LF/CRLF normalization keeps checksum valid even if history.jsonl has CRLF
    hist_path = full_dir / "metrics" / "history.jsonl"
    hist_path.write_bytes(hist_path.read_bytes().replace(b"\n", b"\r\n"))
    load_sarsa_demo(full_dir)

    # Verify corrupted artifact fails checksum validation
    hist_path.write_text(hist_path.read_text(encoding="utf-8") + "corrupt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_sarsa_demo(full_dir)

    # Verify HTML renderers produce valid sections for N08 and N09
    q_v04 = np.zeros((16, 4), dtype=np.float64)
    q_v04[14, 2] = 0.2
    q_v04[10] = [0.1, 0.2, 0.8, 0.3]
    tr1 = _update_sarsa(q_v04.copy(), Transition(14, 2, 0.0, 10, False, False), 1, 0.5, 0.9, True)
    tr2 = _update_sarsa(q_v04.copy(), Transition(14, 2, 0.0, 10, False, False), 2, 0.5, 0.9, True)
    assert "N08 SARSA Theory" in render_sarsa_update(tr1, tr2)
    assert "N09 SARSA Training" in render_sarsa_training(manifest, history, diagnostics, q_full, trace_pair)
