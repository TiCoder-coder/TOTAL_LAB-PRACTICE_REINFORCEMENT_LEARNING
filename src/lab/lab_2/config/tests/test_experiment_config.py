"""Planned assertions for the Lab 2 experiment configuration."""

from src.lab.lab_2.config.experiment_config import ExperimentConfig


def test_default_config_is_deterministic():
    first = ExperimentConfig()
    second = ExperimentConfig()
    assert first == second
    assert first.seed >= 0


def test_config_declares_frozenlake_environment():
    config = ExperimentConfig()
    assert "FrozenLake" in config.env_id

