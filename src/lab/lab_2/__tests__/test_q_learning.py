"""One-step Q-learning checks from the M03 plan."""

import numpy as np
import pytest
from dataclasses import replace
from gymnasium.spaces import Discrete

from src.lab.lab_2.config.experiment_config import ExperimentConfig, build_seed_schedule
from src.lab.lab_2.src.algorithms.q_learning import _update_q, train_q_learning
from src.lab.lab_2.src.contracts import Transition


def test_v03_uses_max_of_next_state_and_changes_one_cell():
    q = np.zeros((16, 4), dtype=np.float64)
    q[14, 2] = 0.2
    q[10] = [0.1, 0.2, 0.8, 0.3]
    q[3, 0] = 100.0
    before = q.copy()
    transition = Transition(14, 2, 0.0, 10, False, False)

    trace = _update_q(q, transition, alpha=0.5, gamma=0.9, bootstrap_on_timeout=True)

    assert trace.next_action is None
    assert trace.bootstrap_value == pytest.approx(0.8)
    assert trace.target == pytest.approx(0.72)
    assert trace.td_error == pytest.approx(0.52)
    assert trace.new_q == pytest.approx(0.46)
    before[14, 2] = 0.46
    np.testing.assert_array_equal(q, before)


def test_self_loop_reads_old_row_before_write():
    q = np.zeros((2, 4), dtype=np.float64)
    q[1, 2] = 0.8

    trace = _update_q(q, Transition(1, 2, 0.0, 1, False, False), 0.5, 0.9, True)

    assert trace.target == pytest.approx(0.72)
    assert q[1, 2] == pytest.approx(0.76)


def test_zero_gamma_ignores_future_values():
    for next_max in (0.8, 100.0):
        q = np.zeros((2, 4), dtype=np.float64)
        q[0, 1] = 0.2
        q[1, 2] = next_max

        trace = _update_q(q, Transition(0, 1, 0.0, 1, False, False), 0.5, 0.0, True)

        assert trace.target == 0.0
        assert q[0, 1] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("reward", "truncated", "expected"),
    [(1.0, False, 0.6), (0.0, False, 0.1), (1.0, True, 0.6)],
)
def test_terminated_never_bootstraps(reward, truncated, expected):
    q = np.zeros((2, 4), dtype=np.float64)
    q[0, 1] = 0.2
    q[1, 3] = 100.0

    trace = _update_q(q, Transition(0, 1, reward, 1, True, truncated), 0.5, 0.9, True)

    assert trace.bootstrap_value == 0.0
    assert trace.target == reward
    assert q[0, 1] == pytest.approx(expected)


@pytest.mark.parametrize(("bootstrap", "expected_target", "expected_q"), [(True, 0.72, 0.46), (False, 0.0, 0.1)])
def test_pure_timeout_follows_config(bootstrap, expected_target, expected_q):
    q = np.zeros((2, 4), dtype=np.float64)
    q[0, 1] = 0.2
    q[1, 3] = 0.8

    trace = _update_q(q, Transition(0, 1, 0.0, 1, False, True), 0.5, 0.9, bootstrap)

    assert trace.target == pytest.approx(expected_target)
    assert q[0, 1] == pytest.approx(expected_q)


def test_invalid_transition_does_not_mutate_q():
    q = np.zeros((2, 4), dtype=np.float64)

    with pytest.raises(ValueError):
        _update_q(q, Transition(0, 4, 0.0, 1, False, False), 0.5, 0.9, True)

    assert np.all(q == 0.0)


class OneStepLake:
    observation_space = Discrete(16)
    action_space = Discrete(4)

    def __init__(self, goal_action=None, timeout=False):
        self.goal_action = goal_action
        self.timeout = timeout
        self.reset_seeds = []
        self.actions = []
        self.closed = False

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        return 0, {}

    def step(self, action):
        self.actions.append(action)
        if self.timeout:
            return 0, 0.0, False, True, {}
        reward = 1.0 if self.goal_action is None or action == self.goal_action else 0.0
        return 1, reward, True, False, {}

    def close(self):
        self.closed = True


class TwoStepLake(OneStepLake):
    def step(self, action):
        self.actions.append(action)
        if len(self.actions) == 1:
            return 1, 0.0, False, False, {}
        return 2, 1.0, True, False, {}


def demo_config(**changes):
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


def test_training_keeps_q_and_rng_across_episodes():
    config = demo_config(training_episodes=2, diagnostic_interval=1)
    seeds = build_seed_schedule(0, config.evaluation_episodes)
    env = OneStepLake()

    result = train_q_learning(env, config, seeds)

    assert result.run_key.algorithm == "q_learning"
    assert result.run_key.decay_id == "1"
    assert [row.result.episode for row in result.history] == [1, 2]
    assert [row.epsilon_used for row in result.history] == [0.0, 0.0]
    assert [row.result.outcome for row in result.history] == ["goal", "goal"]
    assert env.actions == [env.actions[0], env.actions[0]]
    assert result.q_table[0, env.actions[0]] == pytest.approx(0.19)
    assert int(result.q_diagnostics[-1].visits.sum()) == 2
    assert env.reset_seeds == [seeds.train_env_seed, None]
    assert not env.closed


def test_diagnostics_include_final_episode_and_snapshot_independence():
    config = demo_config()
    env = OneStepLake()

    result = train_q_learning(env, config, build_seed_schedule(0, 2))

    assert [item.episode for item in result.q_diagnostics] == [2, 4, 5]
    assert int(result.q_diagnostics[-1].visits.sum()) == 5
    assert np.array_equal(result.q_diagnostics[-1].q_snapshot, result.q_table)
    first_snapshot = result.q_diagnostics[0].q_snapshot.copy()
    result.q_table[0, env.actions[0]] = 0.0
    np.testing.assert_array_equal(result.q_diagnostics[0].q_snapshot, first_snapshot)


def test_same_seed_repeats_actions_history_and_q():
    config = demo_config(epsilon_start=1.0, epsilon_floor=1.0)
    seeds = build_seed_schedule(0, 2)
    first_env, second_env = OneStepLake(goal_action=0), OneStepLake(goal_action=0)

    first = train_q_learning(first_env, config, seeds)
    second = train_q_learning(second_env, config, seeds)

    assert first_env.actions == second_env.actions
    assert first.history == second.history
    np.testing.assert_array_equal(first.q_table, second.q_table)
    for left, right in zip(first.q_diagnostics, second.q_diagnostics):
        np.testing.assert_array_equal(left.q_snapshot, right.q_snapshot)
        np.testing.assert_array_equal(left.visits, right.visits)


def test_history_records_epsilon_before_episode_decay():
    config = demo_config(training_episodes=3, decays=(0.5,), epsilon_start=1.0, epsilon_floor=0.1)

    result = train_q_learning(OneStepLake(), config, build_seed_schedule(0, 2))

    assert [row.epsilon_used for row in result.history] == [1.0, 0.5, 0.25]


def test_timeout_stops_episode_and_records_history():
    config = demo_config(training_episodes=2)
    env = OneStepLake(timeout=True)

    result = train_q_learning(env, config, build_seed_schedule(0, 2))

    assert len(env.actions) == 2
    assert [row.result.outcome for row in result.history] == ["timeout", "timeout"]
    assert all(row.result.steps == 1 and row.result.truncated for row in result.history)


def test_training_rejects_unprojected_config_and_seed_mismatch():
    seeds = build_seed_schedule(0, 2)
    with pytest.raises(ValueError, match="one decay"):
        train_q_learning(OneStepLake(), ExperimentConfig(), seeds)
    with pytest.raises(ValueError, match="matching base seed"):
        train_q_learning(OneStepLake(), demo_config(base_seeds=(1,)), seeds)


def test_trace_observer_receives_real_transition_and_next_policy_action():
    config = demo_config(training_episodes=1, window=1, diagnostic_interval=1, epsilon_start=1.0, epsilon_floor=1.0)
    env = TwoStepLake()
    captured = []

    def observe(trace, next_action, next_action_q):
        captured.append((trace, next_action, next_action_q))
        return True

    train_q_learning(env, config, build_seed_schedule(0, 2), trace_observer=observe)

    assert len(captured) == 1
    trace, next_action, next_action_q = captured[0]
    assert trace.transition.state == 0
    assert trace.transition.action == env.actions[0]
    assert trace.transition.next_state == 1
    assert next_action == env.actions[1]
    assert next_action_q == pytest.approx(0.0)
