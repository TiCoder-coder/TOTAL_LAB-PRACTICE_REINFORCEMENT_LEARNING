from dataclasses import replace

import pytest

from src.lab.lab_2.config.experiment_config import ExperimentConfig, build_seed_schedule


def test_config_rejects_invalid_budget_and_settings():
    config = ExperimentConfig()
    for value in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            replace(config, training_episodes=value)
    with pytest.raises(ValueError):
        replace(config, base_seeds=(0, 0))
    with pytest.raises(ValueError):
        replace(config, alpha=float("nan"))


def test_seed_streams_are_reproducible_and_separate():
    first = build_seed_schedule(0, 5)
    assert first == build_seed_schedule(0, 5)
    longer = build_seed_schedule(0, 6)
    assert first.train_env_seed == longer.train_env_seed
    assert first.train_policy_seed == longer.train_policy_seed
    assert first.eval_env_seeds == longer.eval_env_seeds[:5]
    assert first.train_env_seed != first.train_policy_seed
    assert first.eval_env_seeds != first.eval_policy_seeds

