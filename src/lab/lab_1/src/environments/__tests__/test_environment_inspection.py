import pytest

from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.environments import (
    ENVIRONMENT_METADATA,
    collect_environment_infos,
    describe_environment,
    inspect_environment,
)


def test_inspect_cartpole_reports_spaces_and_metadata() -> None:
    info = inspect_environment("CartPole-v1", EnvironmentConfig())
    assert info.env_id == "CartPole-v1"
    assert info.observation_shape == (4,)
    assert info.action_count == 2
    assert info.observation_names == (
        "Cart position",
        "Cart velocity",
        "Pole angle",
        "Pole angular velocity",
    )
    assert info.observation_units == ("m", "m/s", "rad", "rad/s")
    assert info.action_descriptions == ("Push left", "Push right")
    assert "+1 per step" in info.reward_rule
    assert info.max_episode_steps == 500
    assert "500 steps" in info.truncation_rule
    assert info.environment_options["render_mode"] is None


def test_inspect_mountaincar_respects_configured_goal_velocity() -> None:
    config = EnvironmentConfig(
        environment_kwargs={"MountainCar-v0": {"goal_velocity": 0.02}},
    )
    info = inspect_environment("MountainCar-v0", config)
    assert info.action_count == 3
    assert info.observation_shape == (2,)
    assert len(info.action_descriptions) == 3
    assert info.environment_options["goal_velocity"] == pytest.approx(0.02)
    assert "-1 per step" in info.reward_rule


def test_collect_environment_infos_covers_all_configured_envs() -> None:
    config = EnvironmentConfig(env_ids=("CartPole-v1", "MountainCar-v0"))
    infos = collect_environment_infos(config)
    assert [info.env_id for info in infos] == ["CartPole-v1", "MountainCar-v0"]


def test_describe_environment_rejects_unknown_env() -> None:
    with pytest.raises(ValueError, match="metadata is unavailable"):
        describe_environment("Unknown-v0", object(), 1)


def test_metadata_registry_exposes_both_environments() -> None:
    assert set(ENVIRONMENT_METADATA) == {"CartPole-v1", "MountainCar-v0"}
