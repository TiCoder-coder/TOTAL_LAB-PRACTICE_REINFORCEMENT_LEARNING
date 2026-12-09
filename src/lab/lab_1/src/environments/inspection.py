import platform
import sys
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from math import degrees
from pathlib import Path

from ...config.environment_config import EnvironmentConfig
from ..contracts import EnvironmentInfo, RuntimeReport

_REQUIREMENTS_PATH = Path(__file__).resolve().parents[2] / "requirements.txt"


def get_runtime_report() -> RuntimeReport:
    expected_versions = {}
    for line in _REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement:
            continue
        name, separator, expected_version = requirement.partition("==")
        if not separator or not name.strip() or not expected_version.strip():
            raise ValueError(f"Expected an exact version pin in {_REQUIREMENTS_PATH}: {line!r}")
        expected_versions[name.strip()] = expected_version.strip()

    observed_versions = {}
    for name in expected_versions:
        try:
            observed_versions[name] = version(name)
        except PackageNotFoundError:
            observed_versions[name] = None

    return RuntimeReport(
        python_version=platform.python_version(),
        python_executable=sys.executable,
        expected_versions=expected_versions,
        observed_versions=observed_versions,
        version_mismatches=tuple(
            name for name, expected in expected_versions.items()
            if observed_versions[name] != expected
        ),
    )


def inspect_environment(env_id: str, config: EnvironmentConfig) -> EnvironmentInfo:
    from .factory import make_environment

    env = make_environment(env_id, replace(config, render_mode=None))
    try:
        return _read_environment_info(env_id, env)
    finally:
        env.close()


def collect_environment_infos(config: EnvironmentConfig) -> tuple[EnvironmentInfo, ...]:
    return tuple(inspect_environment(env_id, config) for env_id in config.env_ids)


def _read_environment_info(env_id, env) -> EnvironmentInfo:
    import gymnasium as gym

    wrapper_names = []
    base_env = env
    while isinstance(base_env, gym.Wrapper):
        wrapper_names.append(type(base_env).__name__)
        base_env = base_env.env

    observation_space = env.observation_space
    max_steps = env.spec.max_episode_steps
    options = {"render_mode": base_env.render_mode}
    if env_id == "CartPole-v1":
        names = ("Cart position", "Cart velocity", "Pole angle", "Pole angular velocity")
        units = ("m", "m/s", "rad", "rad/s")
        actions = ("Push left", "Push right")
        options["sutton_barto_reward"] = base_env._sutton_barto_reward
        reward_rule = (
            "0 on non-terminating steps and -1 on the terminating step."
            if base_env._sutton_barto_reward
            else "+1 per step, including the terminating step."
        )
        termination_rule = (
            f"Absolute cart position exceeds {base_env.x_threshold:g} m or "
            f"absolute pole angle exceeds {degrees(base_env.theta_threshold_radians):g} degrees."
        )
    elif env_id == "MountainCar-v0":
        names = ("Car position", "Car velocity")
        units = ("m", "v")
        actions = ("Accelerate left", "Do not accelerate", "Accelerate right")
        options["goal_velocity"] = base_env.goal_velocity
        reward_rule = "-1 per step, including the terminating step."
        termination_rule = (
            f"Position is at least {base_env.goal_position:g} and "
            f"velocity is at least {base_env.goal_velocity:g}."
        )
    else:
        raise ValueError(f"Inspection metadata is unavailable for {env_id!r}")

    return EnvironmentInfo(
        env_id=env_id,
        gymnasium_version=gym.__version__,
        observation_shape=observation_space.shape,
        observation_dtype=str(observation_space.dtype),
        observation_low=observation_space.low.copy(),
        observation_high=observation_space.high.copy(),
        observation_names=names,
        observation_units=units,
        action_count=int(env.action_space.n),
        action_descriptions=actions,
        reward_rule=reward_rule,
        termination_rule=termination_rule,
        truncation_rule=f"TimeLimit reached after {max_steps} steps.",
        max_episode_steps=max_steps,
        wrapper_names=tuple(wrapper_names),
        environment_options=options,
    )
