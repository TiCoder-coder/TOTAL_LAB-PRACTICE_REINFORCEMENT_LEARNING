"""Recording an episode as a step-by-step trace."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...config.environment_config import EnvironmentConfig
from ..contracts import Policy
from ..environments.factory import make_environment


@dataclass(frozen=True)
class StepTrace:
    """Per-step observations, actions and rewards of one episode."""

    env_id: str
    policy_label: str
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    cumulative_rewards: np.ndarray
    terminated: bool
    truncated: bool
    episode_length: int
    episode_return: float


def capture_episode_trace(
    env_id: str,
    policy: Policy,
    env_config: EnvironmentConfig,
    seed: int,
    policy_label: str | None = None,
    max_steps: int | None = None,
) -> StepTrace:
    """Roll out ``policy`` for one episode and record every step.

    ``max_steps`` truncates the rollout early, which is useful for short
    visualizations. The environment is always closed.
    """
    env = make_environment(env_id, env_config)
    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminated_flag = False
    truncated_flag = False

    try:
        obs, _ = env.reset(seed=seed)
        observations.append(np.asarray(obs, dtype=np.float64).copy())
        step_idx = 0
        while True:
            if max_steps is not None and step_idx >= max_steps:
                truncated_flag = True
                break
            action = int(policy(observations[-1], rng))
            next_obs, reward, terminated, truncated, _ = env.step(action)
            actions.append(action)
            rewards.append(float(reward))
            observations.append(np.asarray(next_obs, dtype=np.float64).copy())
            step_idx += 1
            terminated_flag = bool(terminated)
            truncated_flag = bool(truncated)
            if terminated_flag or truncated_flag:
                break
    finally:
        env.close()

    obs_arr = np.asarray(observations, dtype=np.float64)
    act_arr = np.asarray(actions, dtype=np.int64)
    rew_arr = np.asarray(rewards, dtype=np.float64)
    cum_arr = np.cumsum(rew_arr, dtype=np.float64)
    label = policy_label if policy_label is not None else policy.policy_id

    return StepTrace(
        env_id=env_id,
        policy_label=label,
        observations=obs_arr,
        actions=act_arr,
        rewards=rew_arr,
        cumulative_rewards=cum_arr,
        terminated=terminated_flag,
        truncated=truncated_flag,
        episode_length=int(act_arr.size),
        episode_return=float(np.sum(rew_arr)),
    )
