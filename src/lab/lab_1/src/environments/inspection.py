"""Reading the static interface of a Gymnasium environment."""

from __future__ import annotations

from dataclasses import replace

import gymnasium as gym

from ...config.environment_config import EnvironmentConfig
from ..contracts import EnvironmentInfo
from .metadata import describe_environment
from .runtime import get_runtime_report

__all__ = [
    "collect_environment_infos",
    "get_runtime_report",
    "inspect_environment",
]


def inspect_environment(env_id: str, config: EnvironmentConfig) -> EnvironmentInfo:
    """Open ``env_id`` headlessly and describe its spaces, rules and limits."""
    from .factory import make_environment

    env = make_environment(env_id, replace(config, render_mode=None))
    try:
        return _read_environment_info(env_id, env)
    finally:
        env.close()


def collect_environment_infos(config: EnvironmentConfig) -> tuple[EnvironmentInfo, ...]:
    """Describe every environment listed in ``config.env_ids``."""
    return tuple(inspect_environment(env_id, config) for env_id in config.env_ids)


def _read_environment_info(env_id, env) -> EnvironmentInfo:
    wrapper_names = []
    base_env = env
    while isinstance(base_env, gym.Wrapper):
        wrapper_names.append(type(base_env).__name__)
        base_env = base_env.env

    observation_space = env.observation_space
    max_steps = env.spec.max_episode_steps
    metadata = describe_environment(env_id, base_env, max_steps)

    return EnvironmentInfo(
        env_id=env_id,
        gymnasium_version=gym.__version__,
        observation_shape=observation_space.shape,
        observation_dtype=str(observation_space.dtype),
        observation_low=observation_space.low.copy(),
        observation_high=observation_space.high.copy(),
        observation_names=metadata.observation_names,
        observation_units=metadata.observation_units,
        action_count=int(env.action_space.n),
        action_descriptions=metadata.action_descriptions,
        reward_rule=metadata.reward_rule,
        termination_rule=metadata.termination_rule,
        truncation_rule=metadata.truncation_rule(max_steps),
        max_episode_steps=max_steps,
        wrapper_names=tuple(wrapper_names),
        environment_options=metadata.environment_options,
    )
