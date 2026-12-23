"""Per-environment descriptive metadata (state, action, reward, termination).

Each entry is a function of the live Gymnasium environment so the description
matches the actual configured options (thresholds, goal velocity, reward mode)
instead of hard-coded numbers. Adding a new environment means adding one entry
to :data:`ENVIRONMENT_METADATA` rather than editing inspection logic.
"""

from __future__ import annotations

from math import degrees
from typing import Callable, NamedTuple


class EnvironmentMetadata(NamedTuple):
    """Descriptive fields filled into :class:`EnvironmentInfo`."""

    observation_names: tuple[str, ...]
    observation_units: tuple[str, ...]
    action_descriptions: tuple[str, ...]
    reward_rule: str
    termination_rule: str
    environment_options: dict[str, object]
    truncation_rule: Callable[[int], str]


def _cartpole_metadata(base_env, max_steps: int) -> EnvironmentMetadata:
    sutton_barto = base_env._sutton_barto_reward
    reward_rule = (
        "0 on non-terminating steps and -1 on the terminating step."
        if sutton_barto
        else "+1 per step, including the terminating step."
    )
    return EnvironmentMetadata(
        observation_names=("Cart position", "Cart velocity", "Pole angle", "Pole angular velocity"),
        observation_units=("m", "m/s", "rad", "rad/s"),
        action_descriptions=("Push left", "Push right"),
        reward_rule=reward_rule,
        termination_rule=(
            f"Absolute cart position exceeds {base_env.x_threshold:g} m or "
            f"absolute pole angle exceeds {degrees(base_env.theta_threshold_radians):g} degrees."
        ),
        environment_options={
            "render_mode": base_env.render_mode,
            "sutton_barto_reward": sutton_barto,
        },
        truncation_rule=lambda steps: f"TimeLimit reached after {steps} steps.",
    )


def _mountaincar_metadata(base_env, max_steps: int) -> EnvironmentMetadata:
    return EnvironmentMetadata(
        observation_names=("Car position", "Car velocity"),
        observation_units=("m", "v"),
        action_descriptions=("Accelerate left", "Do not accelerate", "Accelerate right"),
        reward_rule="-1 per step, including the terminating step.",
        termination_rule=(
            f"Position is at least {base_env.goal_position:g} and "
            f"velocity is at least {base_env.goal_velocity:g}."
        ),
        environment_options={
            "render_mode": base_env.render_mode,
            "goal_velocity": base_env.goal_velocity,
        },
        truncation_rule=lambda steps: f"TimeLimit reached after {steps} steps.",
    )


ENVIRONMENT_METADATA: dict[str, Callable[[object, int], EnvironmentMetadata]] = {
    "CartPole-v1": _cartpole_metadata,
    "MountainCar-v0": _mountaincar_metadata,
}


def describe_environment(env_id: str, base_env, max_steps: int) -> EnvironmentMetadata:
    """Return metadata for ``env_id``.

    Raises:
        ValueError: If the environment has no registered metadata.
    """
    try:
        builder = ENVIRONMENT_METADATA[env_id]
    except KeyError:
        raise ValueError(f"Inspection metadata is unavailable for {env_id!r}") from None
    return builder(base_env, max_steps)
