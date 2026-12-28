"""One-step tabular SARSA (on-policy TD control) for FrozenLake."""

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


def _state_index(value: object, n_states: int) -> int:
    """Validate and convert an environment observation to a discrete state index."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < n_states:
        raise ValueError("environment returned an invalid state index")
    return int(value)


def _update_sarsa(
    q: np.ndarray,
    transition: Transition,
    next_action: int | None,
    alpha: float,
    gamma: float,
    bootstrap_on_timeout: bool,
) -> UpdateTrace:
    """Cập nhật một bước Q[s, a] theo luật on-policy SARSA và trả về UpdateTrace.

    Args:
        q: np.ndarray — bảng Q float64 hai chiều có thể ghi, shape (n_states, n_actions).
        transition: Transition — bản ghi (s, a, r, s', terminated, truncated).
        next_action: int | None — action a' được behavior policy chọn ở s' trước khi
            ghi Q; phải là int hợp lệ khi bootstrap và None khi terminal hoặc timeout
            không bootstrap.
        alpha: float — hệ số học trong (0, 1].
        gamma: float — hệ số chiết khấu trong [0, 1].
        bootstrap_on_timeout: bool — bật/tắt bootstrap khi chỉ truncated (không terminated).

    Workflow:
        1. Kiểm tra q, transition, alpha, gamma, bootstrap_on_timeout và tính hữu hạn của hai hàng Q.
        2. Xác định should_bootstrap = (not terminated) and (not truncated or bootstrap_on_timeout).
        3. Đọc old_q = Q[s, a] và bootstrap_value = Q[s', a'] (nếu should_bootstrap) trước khi ghi,
           bảo đảm đúng cả trường hợp self-loop s' == s.
        4. Tính target = r + gamma * bootstrap_value, td_error = target - old_q,
           new_q = old_q + alpha * td_error và chỉ ghi duy nhất ô Q[s, a].

    Returns:
        UpdateTrace — bản ghi đầy đủ các giá trị trước/sau cập nhật kèm next_action đã dùng.
    """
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
    n_actions = q.shape[1]
    if not np.isfinite(q[state]).all() or not np.isfinite(q[next_state]).all():
        raise ValueError("Q rows used by transition must be finite")

    should_bootstrap = not transition.terminated and (not transition.truncated or bootstrap_on_timeout)
    if should_bootstrap:
        if isinstance(next_action, bool) or not isinstance(next_action, (int, np.integer)) or not 0 <= int(next_action) < n_actions:
            raise ValueError("next_action must be a valid action index when bootstrapping")
        used_next_action: int | None = int(next_action)
        bootstrap_value = float(q[next_state, used_next_action])
    else:
        if next_action is not None:
            raise ValueError("next_action must be None when not bootstrapping")
        used_next_action = None
        bootstrap_value = 0.0

    old_q = float(q[state, action])
    target = float(transition.reward) + float(gamma) * bootstrap_value
    td_error = target - old_q
    new_q = old_q + float(alpha) * td_error
    if not all(isfinite(value) for value in (target, td_error, new_q)):
        raise ValueError("SARSA update produced a nonfinite value")
    q[state, action] = new_q
    return UpdateTrace(
        transition=transition,
        next_action=used_next_action,
        old_q=old_q,
        bootstrap_value=bootstrap_value,
        target=target,
        td_error=td_error,
        new_q=new_q,
    )


def train_sarsa(
    env: object,
    config: ExperimentConfig,
    seeds: SeedSchedule,
    trace_observer: Callable[[UpdateTrace], bool] | None = None,
    *,
    episode_callback: Callable[[dict], None] | None = None,
    resume_state: dict | None = None,
) -> TrainingResult:
    """Huấn luyện một lượt SARSA (on-policy TD control), giữ nguyên Q và RNG qua các episode.

    Args:
        env: object — môi trường Gymnasium có observation_space và action_space kiểu Discrete;
            bên gọi sở hữu và chịu trách nhiệm đóng env.
        config: ExperimentConfig — cấu hình đã chiếu về đúng một decay và một base_seed.
        seeds: SeedSchedule — lịch seed độc lập khớp với config.base_seeds[0].
        trace_observer: Callable[[UpdateTrace], bool] | None — callback tùy chọn ghi lại
            UpdateTrace trong lúc huấn luyện; trả True để dừng bắt trace.

    Workflow:
        1. Kiểm tra config, seeds và không gian rời rạc; tạo RunKey("sarsa", decay_id, base_seed),
           khởi tạo Q mới bằng init_q() và RNG bằng np.random.RandomState(train_policy_seed).
        2. Đầu mỗi episode: reset env (chỉ truyền train_env_seed ở episode 1), chọn action đầu a
           từ behavior policy ε-greedy.
        3. Trong vòng bước: gọi env.step(a) tạo Transition D04; nếu cần bootstrap thì chọn a'
           trên bảng Q chưa sửa đúng một lần; cập nhật Q[s, a] bằng _update_sarsa().
        4. Nếu terminated hoặc truncated thì dừng episode; ngược lại tái sử dụng (s, a) <- (s', a')
           mà không gọi lại policy.
        5. Cuối episode: ghi D06/D07 với epsilon vừa dùng, lưu snapshot D08 tại các mốc chẩn đoán
           và episode cuối, rồi giảm epsilon bằng next_epsilon().

    Returns:
        TrainingResult — gói D09 gồm run_key, config, seeds, q_table, history và q_diagnostics.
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
    run_key = RunKey("sarsa", format(config.decays[0], ".15g"), seeds.base_seed)
    q = init_q(n_states, n_actions)
    visits = np.zeros_like(q, dtype=np.int64)
    rng = np.random.RandomState(seeds.train_policy_seed)
    epsilon = config.epsilon_start
    history: list[TrainingRow] = []
    diagnostics: list[QDiagnostic] = []
    previous_q = q.copy()
    trace_done = False
    completed = 0

    if resume_state is not None:
        if resume_state["config"] != asdict(config) or resume_state["seeds"] != asdict(seeds):
            raise ValueError("resume config or seeds disagree")
        completed = resume_state["completed"]
        if type(completed) is not int or not 0 <= completed <= config.training_episodes:
            raise ValueError("invalid resume episode")
        q = np.array(resume_state["q"], dtype=np.float64, copy=True)
        visits = np.array(resume_state["visits"], dtype=np.int64, copy=True)
        previous_q = np.array(resume_state["previous_q"], dtype=np.float64, copy=True)
        if q.shape != (n_states, n_actions) or visits.shape != q.shape or previous_q.shape != q.shape:
            raise ValueError("resume array shape mismatch")
        history = list(resume_state["history"])
        diagnostics = list(resume_state["diagnostics"])
        if len(history) != completed:
            raise ValueError("resume history length mismatch")
        epsilon = resume_state["epsilon"]
        rng.set_state(resume_state["policy_rng"])
        if completed and resume_state.get("env_rng") is not None:
            env.unwrapped.np_random.bit_generator.state = deepcopy(resume_state["env_rng"])
        trace_done = bool(resume_state.get("trace_done", False))

    def _snapshot(episode_num: int) -> dict:
        env_rng = (
            deepcopy(env.unwrapped.np_random.bit_generator.state)
            if episode_num and hasattr(env, "unwrapped") and hasattr(env.unwrapped, "np_random")
            else None
        )
        return {
            "config": asdict(config),
            "seeds": asdict(seeds),
            "completed": episode_num,
            "q": q,
            "visits": visits,
            "previous_q": previous_q,
            "epsilon": epsilon,
            "history": history,
            "diagnostics": diagnostics,
            "policy_rng": rng.get_state(),
            "env_rng": env_rng,
            "trace_done": trace_done,
        }

    for episode in range(completed + 1, config.training_episodes + 1):
        observation, _ = env.reset(seed=seeds.train_env_seed) if episode == 1 else env.reset()
        state = _state_index(observation, n_states)
        action = choose_action(q, state, epsilon, rng)
        reward_sum = 0.0
        steps = 0

        while True:
            next_observation, reward, terminated, truncated, _ = env.step(action)
            next_state = _state_index(next_observation, n_states)
            transition = Transition(state, action, reward, next_state, terminated, truncated)
            should_bootstrap = not terminated and (not truncated or config.bootstrap_on_timeout)
            next_action = choose_action(q, next_state, epsilon, rng) if should_bootstrap else None
            trace = _update_sarsa(
                q,
                transition,
                next_action,
                config.alpha,
                config.gamma,
                config.bootstrap_on_timeout,
            )
            visits[state, action] += 1
            reward_sum += float(reward)
            steps += 1
            if trace_observer is not None and not trace_done:
                trace_done = trace_observer(trace)
                if type(trace_done) is not bool:
                    raise TypeError("trace_observer must return bool")
            if terminated or truncated:
                break
            assert next_action is not None
            state, action = next_state, next_action

        outcome = (
            "goal"
            if terminated and reward_sum == 1.0
            else "hole"
            if terminated and reward_sum == 0.0
            else "timeout"
        )
        result = EpisodeResult(episode, reward_sum, steps, terminated, truncated, outcome)
        history.append(TrainingRow(run_key, result, epsilon))
        if episode % config.diagnostic_interval == 0 or episode == config.training_episodes:
            max_abs_delta = float(np.max(np.abs(q - previous_q)))
            diagnostics.append(
                QDiagnostic(episode, q, max_abs_delta, visits, int(np.count_nonzero(visits)))
            )
            previous_q = q.copy()
        epsilon = next_epsilon(epsilon, config.decays[0], config.epsilon_floor)
        if episode_callback is not None:
            episode_callback(_snapshot(episode))

    return TrainingResult(run_key, config, seeds, q, tuple(history), tuple(diagnostics))
