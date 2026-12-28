"""Planned assertions for the Lab 2 experiment configuration."""

from src.lab.lab_2.config.experiment_config import ExperimentConfig


def test_default_config_is_deterministic():
    first = ExperimentConfig()
    second = ExperimentConfig()
    assert first == second
    assert first.base_seeds
    assert all(type(seed) is int and seed >= 0 for seed in first.base_seeds)
    assert len(set(first.base_seeds)) == len(first.base_seeds)


def test_config_declares_frozenlake_environment():
    config = ExperimentConfig()
    assert "FrozenLake" in config.env_id

