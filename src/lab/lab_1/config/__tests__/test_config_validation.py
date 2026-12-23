from dataclasses import replace

import pytest

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.config.evaluation_config import EvaluationConfig
from src.lab.lab_1.src.contracts import BaselineConfig


def test_environment_config_rejects_invalid_values() -> None:
    assert EnvironmentConfig().render_mode is None
    with pytest.raises(ValueError):
        EnvironmentConfig(render_mode="bad")
    with pytest.raises(ValueError):
        EnvironmentConfig(master_seed=-5)
    with pytest.raises(ValueError):
        EnvironmentConfig(max_episode_steps_by_env={"CartPole-v1": -1})


def test_discretization_config_fingerprint_and_validation() -> None:
    first = DiscretizationConfig()
    second = DiscretizationConfig()
    assert first.fingerprint() == second.fingerprint()
    assert first.fingerprint() != DiscretizationConfig(bins=(5, 10, 10, 10)).fingerprint()
    with pytest.raises(ValueError):
        DiscretizationConfig(bins=(10, 10, 10))
    with pytest.raises(ValueError):
        DiscretizationConfig(index_order="F")


def test_dp_config_fingerprint_and_validation() -> None:
    assert DPConfig().fingerprint() == DPConfig().fingerprint()
    assert DPConfig().fingerprint() != DPConfig(gamma=0.9).fingerprint()
    with pytest.raises(ValueError):
        DPConfig(gamma=1.0)
    with pytest.raises(ValueError):
        DPConfig(vi_tolerance=0.0)
    with pytest.raises(ValueError):
        DPConfig(sampling_checkpoints=(100, 50))


def test_evaluation_config_fingerprint_and_validation() -> None:
    first = EvaluationConfig()
    assert first.fingerprint() == EvaluationConfig().fingerprint()
    assert first.fingerprint() != EvaluationConfig(episodes_per_policy=50).fingerprint()
    with pytest.raises(ValueError):
        EvaluationConfig(episodes_per_policy=1)
    with pytest.raises(ValueError):
        EvaluationConfig(policy_ids=("a", "b", "b"))
    with pytest.raises(ValueError):
        EvaluationConfig(episodes_per_policy=5, rolling_window=10)
    with pytest.raises(ValueError):
        EvaluationConfig(comparison_tolerance=0.0)


def test_baseline_config_contract_is_reused() -> None:
    config = BaselineConfig(episodes_per_environment=4, rolling_window=2)
    assert config.episodes_per_environment == 4
    with pytest.raises(ValueError):
        BaselineConfig(episodes_per_environment=1)
    with pytest.raises(ValueError):
        replace(config, rolling_window=0)


def test_fingerprints_are_stable_across_rebuilds() -> None:
    configs = (EnvironmentConfig(), DiscretizationConfig(), DPConfig(), EvaluationConfig())
    for config in configs:
        if hasattr(config, "fingerprint"):
            assert config.fingerprint() == type(config)().fingerprint()
