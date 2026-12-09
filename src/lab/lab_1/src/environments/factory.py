import gymnasium as gym

from ...config.environment_config import EnvironmentConfig


def make_environment(env_id: str, config: EnvironmentConfig) -> gym.Env:
    if env_id not in config.env_ids:
        raise ValueError(f"Unsupported environment ID: {env_id!r}")

    try:
        max_episode_steps = config.max_episode_steps_by_env[env_id]
    except KeyError as exc:
        raise ValueError(f"Missing max_episode_steps_by_env entry for {env_id!r}") from exc

    options = config.environment_kwargs.get(env_id, {})
    duplicate_options = options.keys() & {"render_mode", "max_episode_steps"}
    if duplicate_options:
        names = ", ".join(sorted(duplicate_options))
        raise ValueError(f"Duplicate environment options for {env_id!r}: {names}")

    return gym.make(
        env_id,
        render_mode=config.render_mode,
        max_episode_steps=max_episode_steps,
        **options,
    )
