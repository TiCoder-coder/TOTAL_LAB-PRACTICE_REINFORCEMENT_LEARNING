"""Running a single episode against a Gymnasium environment."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from numpy.random import default_rng

from ...contracts import EpisodeResult, EpisodeSeeds, Policy, RawTransition, TransitionSink
from .validation import (
    fallback_count,
    observation_snapshot,
    policy_id,
    validate_seeds,
)


def run_episode(
    env: gym.Env,
    policy: Policy,
    seeds: EpisodeSeeds,
    episode_index: int,
    transition_sink: TransitionSink | None = None,
) -> EpisodeResult:
    """Execute one episode and return its return, length and terminal flags.

    The policy receives a read-only observation copy and an RNG seeded from
    ``seeds.action_seed``, so reruns are reproducible. If ``transition_sink``
    is given, each raw transition is forwarded to it.

    Raises:
        ValueError: On invalid seeds/index, a malformed policy output, a
            non-finite reward, or inconsistent fallback instrumentation.
    """
    if type(episode_index) is not int or episode_index < 0:
        raise ValueError("episode_index must be a nonnegative integer")
    validate_seeds(seeds)
    current_policy_id = policy_id(policy)
    fallback_start = fallback_count(policy)
    fallback_previous = fallback_start

    observation, _ = env.reset(seed=seeds.reset_seed)
    observation = observation_snapshot(observation)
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

        fallback_current = fallback_count(policy)
        if (fallback_current is None) != (fallback_previous is None):
            raise ValueError("policy fallback instrumentation changed during the episode")
        if fallback_previous is not None and fallback_current is not None:
            if fallback_current - fallback_previous not in (0, 1):
                raise ValueError("fallback_steps must increase by zero or one per decision")
        fallback_previous = fallback_current

        next_observation, reward, terminated, truncated, _ = env.step(action)
        next_observation = observation_snapshot(next_observation)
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
                    policy_id=current_policy_id,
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
        policy_id=current_policy_id,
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
