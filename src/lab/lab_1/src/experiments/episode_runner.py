from __future__ import annotations

import gymnasium as gym
import numpy as np
from numpy.random import default_rng

from ...config.environment_config import EnvironmentConfig
from ..contracts import (
    EpisodeResult,
    EpisodeSeeds,
    Policy,
    RawTransition,
    SeedSchedule,
    TransitionSink,
)
from ..environments.factory import make_environment


def _validate_seeds(seeds: EpisodeSeeds) -> None:
    if type(seeds.reset_seed) is not int or seeds.reset_seed < 0:
        raise ValueError("reset_seed must be a nonnegative integer")
    if type(seeds.action_seed) is not int or seeds.action_seed < 0:
        raise ValueError("action_seed must be a nonnegative integer")


def _policy_id(policy: Policy) -> str:
    policy_id = getattr(policy, "policy_id", None)
    if not isinstance(policy_id, str) or not policy_id.strip():
        raise ValueError("policy must expose a nonblank policy_id")
    return policy_id


def _fallback_count(policy: Policy) -> int | None:
    count = getattr(policy, "fallback_steps", None)
    if count is None:
        return None
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
        raise ValueError("policy fallback_steps must be a nonnegative integer or None")
    if count < 0:
        raise ValueError("policy fallback_steps must be a nonnegative integer or None")
    return int(count)


def _observation_snapshot(observation) -> np.ndarray:
    snapshot = np.asarray(observation).copy()
    if snapshot.ndim != 1 or not np.issubdtype(snapshot.dtype, np.number):
        raise ValueError("observation must be a one-dimensional numeric array")
    if not np.isfinite(snapshot).all():
        raise ValueError("observation must be finite")
    return snapshot


def run_episode(
    env: gym.Env,
    policy: Policy,
    seeds: EpisodeSeeds,
    episode_index: int,
    transition_sink: TransitionSink | None = None,
) -> EpisodeResult:
    if type(episode_index) is not int or episode_index < 0:
        raise ValueError("episode_index must be a nonnegative integer")
    _validate_seeds(seeds)
    policy_id = _policy_id(policy)
    fallback_start = _fallback_count(policy)
    fallback_previous = fallback_start

    observation, _ = env.reset(seed=seeds.reset_seed)
    observation = _observation_snapshot(observation)
    action_rng = default_rng(seeds.action_seed)
    episode_return = 0.0
    episode_length = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        policy_observation = observation.copy()
        policy_observation.setflags(write=False)
        action = policy(policy_observation, action_rng)
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise ValueError("policy must return an integer action")
        action = int(action)
        if not env.action_space.contains(action):
            raise ValueError(f"policy returned invalid action {action}")

        fallback_current = _fallback_count(policy)
        if (fallback_current is None) != (fallback_previous is None):
            raise ValueError("policy fallback instrumentation changed during the episode")
        if fallback_previous is not None and fallback_current is not None:
            if fallback_current - fallback_previous not in (0, 1):
                raise ValueError("fallback_steps must increase by zero or one per decision")
        fallback_previous = fallback_current

        next_observation, reward, terminated, truncated, _ = env.step(action)
        next_observation = _observation_snapshot(next_observation)
        if not isinstance(terminated, (bool, np.bool_)) or not isinstance(
            truncated, (bool, np.bool_)
        ):
            raise ValueError("environment termination flags must be boolean")
        reward = float(reward)
        if not np.isfinite(reward):
            raise ValueError("environment reward must be finite")

        episode_return += reward
        if not np.isfinite(episode_return):
            raise ValueError("episode return must be finite")
        episode_length += 1

        if transition_sink is not None:
            transition_sink(
                RawTransition(
                    env_id=env.spec.id if env.spec is not None else "unknown",
                    policy_id=policy_id,
                    episode_index=episode_index,
                    step_index=episode_length - 1,
                    observation=np.asarray(observation).copy(),
                    action=action,
                    reward=reward,
                    next_observation=np.asarray(next_observation).copy(),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    reset_seed=seeds.reset_seed,
                    action_seed=seeds.action_seed,
                )
            )

        observation = next_observation

    return EpisodeResult(
        env_id=env.spec.id if env.spec is not None else "unknown",
        policy_id=policy_id,
        episode_index=episode_index,
        reset_seed=seeds.reset_seed,
        action_seed=seeds.action_seed,
        episode_return=episode_return,
        episode_length=episode_length,
        terminated=bool(terminated),
        truncated=bool(truncated),
        fallback_steps=(
            fallback_previous - fallback_start
            if fallback_previous is not None and fallback_start is not None
            else None
        ),
    )


def run_episodes(
    env_id: str,
    policy: Policy,
    environment_config: EnvironmentConfig,
    seeds: SeedSchedule,
    transition_sink: TransitionSink | None = None,
) -> tuple[EpisodeResult, ...]:
    if seeds.environment_id != env_id:
        raise ValueError("seed schedule environment_id does not match env_id")
    policy_id = _policy_id(policy)
    if seeds.policy_id != policy_id:
        raise ValueError("seed schedule policy_id does not match policy")
    if not isinstance(seeds.stream_name, str) or not seeds.stream_name.strip():
        raise ValueError("seed schedule stream_name must be a nonblank string")
    if not seeds.episode_seeds:
        raise ValueError("seed schedule must contain at least one episode")
    for episode_seeds in seeds.episode_seeds:
        _validate_seeds(episode_seeds)

    env = make_environment(env_id, environment_config)
    try:
        results = []
        for episode_index, episode_seeds in enumerate(seeds.episode_seeds):
            results.append(
                run_episode(env, policy, episode_seeds, episode_index, transition_sink)
            )
        return tuple(results)
    finally:
        env.close()
