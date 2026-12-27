import numpy as np
import pytest

from src.lab.lab_2.src.contracts import (
    EnvironmentInfo, EpisodeResult, QDiagnostic, RunKey, RunSummary, TrainingResult,
    Transition,
)
from src.lab.lab_2.config.experiment_config import ExperimentConfig, build_seed_schedule


def test_contracts_work_before_trainers_exist():
    info = EnvironmentInfo("FrozenLake-v1", ("SFFF", "FHFH", "FFFH", "HFFG"), 16, 4,
                           ("left", "down", "right", "up"), True, 100, "default")
    assert info.n_states == 16
    Transition(0, 3, 0.0, 1, False, False).validate(16, 4)
    for bad in (Transition(16, 3, 0.0, 1, False, False),
                Transition(0, 4, 0.0, 1, False, False)):
        with pytest.raises(ValueError):
            bad.validate(16, 4)
    goal = EpisodeResult(2, 1.0, 3, True, False, "goal")
    hole = EpisodeResult(3, 0.0, 2, True, False, "hole")
    timeout = EpisodeResult(4, 0.0, 4, False, True, "timeout")
    key = RunKey("q_learning", "0.999", 0)
    summary = RunSummary(key, "train", 2, 4, 3, 1.0, 1, 1, 1, 3.0)
    assert summary.episodes == 3
    with pytest.raises(ValueError):
        RunSummary(key, "train", 2, 4, 3, 1.0, 1, 2, 1, 3.0)


def test_q_snapshot_and_training_key_validation():
    q = np.zeros((16, 4), dtype=np.float64)
    visits = np.zeros((16, 4), dtype=np.int64)
    diagnostic = QDiagnostic(1, q, 0.0, visits, 0)
    q[0, 1] = 1.0
    assert diagnostic.q_snapshot[0, 1] == 0.0
    key = RunKey("sarsa", "0.999", 0)
    config = ExperimentConfig()
    schedule = build_seed_schedule(0, 2)
    result = TrainingResult(key, config, schedule, q, (), ())
    assert result.run_key == key
    with pytest.raises(ValueError, match="final Q diagnostic"):
        TrainingResult(key, config, schedule, q, (), (diagnostic,))
    with pytest.raises(ValueError):
        TrainingResult(RunKey("sarsa", "0.999", 1), config, schedule, q, (), ())

