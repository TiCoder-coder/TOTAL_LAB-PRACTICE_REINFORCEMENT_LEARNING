"""One-step tabular Q-learning update for the FrozenLake trainer."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from math import isfinite

import numpy as np
from gymnasium.spaces import Discrete

from ...config.experiment_config import ExperimentConfig
from ..contracts import (
    EpisodeResult,
    QDiagnostic,
    RunKey,
    SeedSchedule,
    TrainingResult,
    TrainingRow,
    Transition,
    UpdateTrace,
)
from ..policies.epsilon_greedy import choose_action, init_q, next_epsilon


def _update_q(
    q: np.ndarray,
    transition: Transition,
    alpha: float,
    gamma: float,
    bootstrap_on_timeout: bool,
) -> UpdateTrace:
    """Update Q[state, action] once and return the values used by the update."""
    if not isinstance(q, np.ndarray) or q.ndim != 2 or 0 in q.shape or q.dtype != np.float64:
        raise ValueError("q must be a nonempty float64 matrix")
    if not q.flags.writeable:
        raise ValueError("q must be writable")
    if not isinstance(transition, Transition):
        raise TypeError("transition must be a Transition")
    transition.validate(*q.shape)
    for name, value, lower, strict_lower in (("alpha", alpha, 0.0, True), ("gamma", gamma, 0.0, False)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) or not isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
        if value > 1.0 or (value <= lower if strict_lower else value < lower):
            raise ValueError(f"{name} outside valid range")
    if type(bootstrap_on_timeout) is not bool:
        raise ValueError("bootstrap_on_timeout must be bool")

    state, action, next_state = transition.state, transition.action, transition.next_state
    if not np.isfinite(q[state]).all() or not np.isfinite(q[next_state]).all():
        raise ValueError("Q rows used by transition must be finite")
    old_q = float(q[state, action])
    should_bootstrap = not transition.terminated and (not transition.truncated or bootstrap_on_timeout)
    bootstrap_value = float(np.max(q[next_state])) if should_bootstrap else 0.0
    target = float(transition.reward) + float(gamma) * bootstrap_value
    td_error = target - old_q
    new_q = old_q + float(alpha) * td_error
    if not all(isfinite(value) for value in (target, td_error, new_q)):
        raise ValueError("Q update produced a nonfinite value")
    q[state, action] = new_q
    return UpdateTrace(
        transition=transition,
        next_action=None,
        old_q=old_q,
        bootstrap_value=bootstrap_value,
        target=target,
        td_error=td_error,
        new_q=new_q,
    )


def _state_index(value: object, n_states: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < n_states:
        raise ValueError("environment returned an invalid state index")
    return int(value)


def train_q_learning(
    env: object,
    config: ExperimentConfig,
    seeds: SeedSchedule,
    trace_observer: Callable[[UpdateTrace, int, float], bool] | None = None,
    *,
    episode_callback: Callable[[dict], None] | None = None,
    resume_state: dict | None = None,
) -> TrainingResult:
    """Train one Q-learning run, preserving Q and policy RNG across episodes.

    The caller owns and closes env. The config must contain one decay and one
    base seed; experiment orchestration remains outside this trainer.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be ExperimentConfig")
    if not isinstance(seeds, SeedSchedule):
        raise TypeError("seeds must be SeedSchedule")
    if len(config.decays) != 1 or config.base_seeds != (seeds.base_seed,):
        raise ValueError("training requires one decay and the matching base seed")
    if len(seeds.eval_env_seeds) != config.evaluation_episodes:
        raise ValueError("seed schedule evaluation length disagrees with config")
    observation_space = getattr(env, "observation_space", None)
    action_space = getattr(env, "action_space", None)
    if not isinstance(observation_space, Discrete) or not isinstance(action_space, Discrete):
        raise ValueError("training requires discrete state and action spaces")
    n_states, n_actions = int(observation_space.n), int(action_space.n)
    run_key = RunKey("q_learning", format(config.decays[0], ".15g"), seeds.base_seed)
    q = init_q(n_states, n_actions)
    visits = np.zeros_like(q, dtype=np.int64)
    rng = np.random.RandomState(seeds.train_policy_seed)
    epsilon = config.epsilon_start
    history: list[TrainingRow] = []
    diagnostics: list[QDiagnostic] = []
    previous_q = q.copy()

    trace_captured = False
    evidence = None
    completed = 0
    if resume_state is not None:
        if resume_state['config'] != asdict(config) or resume_state['seeds'] != asdict(seeds):
            raise ValueError('resume config or seeds disagree')
        completed = resume_state['completed']
        if type(completed) is not int or not 0 <= completed <= config.training_episodes:
            raise ValueError('invalid resume episode')
        q = np.array(resume_state['q'], dtype=np.float64, copy=True)
        visits = np.array(resume_state['visits'], dtype=np.int64, copy=True)
        previous_q = np.array(resume_state['previous_q'], dtype=np.float64, copy=True)
        if q.shape != (n_states, n_actions) or visits.shape != q.shape or previous_q.shape != q.shape:
            raise ValueError('resume array shape mismatch')
        history = list(resume_state['history'])
        diagnostics = list(resume_state['diagnostics'])
        if len(history) != completed:
            raise ValueError('resume history length mismatch')
        epsilon = resume_state['epsilon']
        rng.set_state(resume_state['policy_rng'])
        if completed:
            env.unwrapped.np_random.bit_generator.state = deepcopy(resume_state['env_rng'])
        trace_captured = resume_state['trace_captured']
        evidence = deepcopy(resume_state['evidence'])

    def snapshot(episode: int) -> dict:
        return dict(config=asdict(config), seeds=asdict(seeds), completed=episode,
                    q=q, visits=visits, previous_q=previous_q, epsilon=epsilon,
                    history=history, diagnostics=diagnostics, policy_rng=rng.get_state(),
                    env_rng=deepcopy(env.unwrapped.np_random.bit_generator.state) if episode else None,
                    trace_captured=trace_captured, evidence=evidence)

    if episode_callback is not None and resume_state is None:
        episode_callback(snapshot(0))
    for episode in range(completed + 1, config.training_episodes + 1):
        observation, _ = env.reset(seed=seeds.train_env_seed) if episode == 1 else env.reset()
        state = _state_index(observation, n_states)
        reward_sum = 0.0
        steps = 0
        pending_trace: UpdateTrace | None = None
        pending_evidence = None
        while True:
            action = choose_action(q, state, epsilon, rng)
            if pending_evidence is not None:
                record = {**pending_evidence, 'actual_next_action': action,
                          'actual_next_action_q': float(q[state, action])}
                if evidence is None or (not evidence['off_policy_example'] and
                                        record['actual_next_action_q'] < record['bootstrap_value']):
                    record['off_policy_example'] = record['actual_next_action_q'] < record['bootstrap_value']
                    evidence = record
                pending_evidence = None
            if pending_trace is not None and trace_observer is not None and not trace_captured:
                trace_captured = trace_observer(pending_trace, action, float(q[state, action]))
                if type(trace_captured) is not bool:
                    raise TypeError("trace_observer must return bool")
                pending_trace = None
            next_observation, reward, terminated, truncated, _ = env.step(action)
            next_state = _state_index(next_observation, n_states)
            transition = Transition(state, action, reward, next_state, terminated, truncated)
            next_row = q[next_state].copy()
            trace = _update_q(q, transition, config.alpha, config.gamma, config.bootstrap_on_timeout)
            visits[state, action] += 1
            reward_sum += float(reward)
            steps += 1
            if terminated or truncated:
                break
            if next_state != state and (evidence is None or not evidence['off_policy_example']):
                pending_evidence = dict(
                    episode=episode, step=steps, epsilon_used=epsilon,
                    transition=asdict(transition), old_q=trace.old_q,
                    next_q_row=next_row.tolist(), bootstrap_value=trace.bootstrap_value,
                    target=trace.target, td_error=trace.td_error, new_q=trace.new_q,
                )
            if trace_observer is not None and not trace_captured and next_state != state:
                pending_trace = trace
            state = next_state

        outcome = "goal" if terminated and reward_sum == 1.0 else "hole" if terminated and reward_sum == 0.0 else "timeout"
        result = EpisodeResult(episode, reward_sum, steps, terminated, truncated, outcome)
        history.append(TrainingRow(run_key, result, epsilon))
        epsilon = next_epsilon(epsilon, config.decays[0], config.epsilon_floor)
        if episode % config.diagnostic_interval == 0 or episode == config.training_episodes:
            max_abs_delta = float(np.max(np.abs(q - previous_q)))
            diagnostics.append(QDiagnostic(episode, q, max_abs_delta, visits, int(np.count_nonzero(visits))))
            previous_q = q.copy()
        if episode_callback is not None:
            episode_callback(snapshot(episode))

    return TrainingResult(run_key, config, seeds, q, tuple(history), tuple(diagnostics))
