import numpy as np
import pytest

from src.lab.lab_1.config.baseline_config import BaselineConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.experiments.baseline import (
    configuration_payload,
    fingerprint,
    make_seed_schedule,
    stable_identifier,
)


def test_stable_identifier_deterministic_32_bit() -> None:
    value = stable_identifier("baseline")
    assert 0 <= value < 2**32
    assert value == stable_identifier("baseline")
    assert value != stable_identifier("evaluation")


def test_make_seed_schedule_pairs_reset_and_action_seeds() -> None:
    env_config = EnvironmentConfig(master_seed=11)
    baseline_config = BaselineConfig(episodes_per_environment=3)
    schedule = make_seed_schedule(env_config, baseline_config, "CartPole-v1")
    assert schedule.environment_id == "CartPole-v1"
    assert schedule.policy_id == baseline_config.policy_id
    assert schedule.stream_name == baseline_config.seed_stream_name
    assert len(schedule.episode_seeds) == 3
    same = make_seed_schedule(env_config, baseline_config, "CartPole-v1")
    assert schedule == same
    other_env = make_seed_schedule(env_config, baseline_config, "MountainCar-v0")
    assert other_env.episode_seeds != schedule.episode_seeds
    for seeds in schedule.episode_seeds:
        assert seeds.reset_seed >= 0 and seeds.action_seed >= 0


def test_configuration_payload_and_fingerprint_are_stable() -> None:
    env_config = EnvironmentConfig()
    baseline_config = BaselineConfig()
    payload = configuration_payload(env_config, baseline_config)
    assert payload["environment"]["master_seed"] == 42
    assert payload["baseline"]["episodes_per_environment"] == 100
    assert fingerprint(payload) == fingerprint(configuration_payload(env_config, baseline_config))
    assert fingerprint(payload) != fingerprint(
        configuration_payload(EnvironmentConfig(master_seed=43), baseline_config)
    )
    assert len(fingerprint(payload)) == 64
