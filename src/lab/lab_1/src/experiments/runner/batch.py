"""Running a batch of episodes described by a seed schedule."""

from __future__ import annotations

from ....config.environment_config import EnvironmentConfig
from ...contracts import EpisodeResult, Policy, SeedSchedule, TransitionSink
from ...environments.factory import make_environment
from .episode import run_episode
from .validation import policy_id, validate_seeds


def run_episodes(
    env_id: str,
    policy: Policy,
    environment_config: EnvironmentConfig,
    seeds: SeedSchedule,
    transition_sink: TransitionSink | None = None,
) -> tuple[EpisodeResult, ...]:
    """Run every episode in ``seeds`` against one environment instance.

    Raises:
        ValueError: If the schedule's environment or policy does not match, or
            it contains no episodes.
    """
    if seeds.environment_id != env_id:
        raise ValueError("seed schedule environment_id does not match env_id")
    current_policy_id = policy_id(policy)
    if seeds.policy_id != current_policy_id:
        raise ValueError("seed schedule policy_id does not match policy")
    if not isinstance(seeds.stream_name, str) or not seeds.stream_name.strip():
        raise ValueError("seed schedule stream_name must be a nonblank string")
    if not seeds.episode_seeds:
        raise ValueError("seed schedule must contain at least one episode")
    for episode_seeds in seeds.episode_seeds:
        validate_seeds(episode_seeds)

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
