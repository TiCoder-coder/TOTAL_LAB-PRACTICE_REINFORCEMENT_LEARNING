import numpy as np
import pytest

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.contracts import RawTransition, TransitionRecord
from src.lab.lab_1.src.mdp.discretization import build_discretizer
from src.lab.lab_1.src.mdp.sampling import (
    build_seed_schedule,
    compute_coverage,
    encode_transitions,
    episode_budget,
    stable_identifier,
)
from src.lab.lab_1.src.mdp.sampling.seeds import build_seed_schedule as seeds_schedule


def _raw(observation, action, reward, next_observation, terminated=False, truncated=False, episode=0, step=0):
    return RawTransition(
        env_id="CartPole-v1",
        policy_id="random",
        episode_index=episode,
        step_index=step,
        observation=np.asarray(observation, dtype=np.float64),
        action=action,
        reward=reward,
        next_observation=np.asarray(next_observation, dtype=np.float64),
        terminated=terminated,
        truncated=truncated,
        reset_seed=1,
        action_seed=2,
    )


def test_stable_identifier_is_deterministic_and_nonnegative() -> None:
    assert stable_identifier("sampling") == stable_identifier("sampling")
    assert stable_identifier("sampling") != stable_identifier("validation")
    assert stable_identifier("x") >= 0


def test_build_seed_schedule_is_reproducible() -> None:
    env_cfg = EnvironmentConfig()
    dp_cfg = DPConfig()
    first = build_seed_schedule(env_cfg, dp_cfg, "CartPole-v1", 4)
    second = seeds_schedule(env_cfg, dp_cfg, "CartPole-v1", 4)
    assert first == second
    assert len(first.episode_seeds) == 4
    assert first.policy_id == "random"
    assert first.stream_name == dp_cfg.sampling_seed_stream_name
    for seeds in first.episode_seeds:
        assert seeds.reset_seed >= 0 and seeds.action_seed >= 0
    other = build_seed_schedule(env_cfg, dp_cfg, "MountainCar-v0", 4)
    assert other.episode_seeds != first.episode_seeds


def test_episode_budget_respects_cap_and_validates() -> None:
    assert episode_budget(2, 100) == 100
    assert episode_budget(500, 100) == 500
    with pytest.raises(ValueError):
        episode_budget(0, 100)


def test_encode_transitions_maps_termination_to_sentinel() -> None:
    discretizer = build_discretizer(DiscretizationConfig())
    raw = [
        _raw(np.zeros(4), 0, 1.0, np.ones(4), terminated=False),
        _raw(np.ones(4), 1, 1.0, np.zeros(4), terminated=True),
    ]
    records = encode_transitions(raw, discretizer)
    assert len(records) == 2
    assert all(isinstance(record, TransitionRecord) for record in records)
    assert records[0].next_state_index < discretizer.num_states
    assert records[1].next_state_index == discretizer.terminal_index
    assert [record.sample_id for record in records] == [0, 1]


def test_compute_coverage_counts_pairs_and_edges() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    records = (
        TransitionRecord(0, 0, 1.0, 1, False, False, 0, 0, 0),
        TransitionRecord(0, 0, 1.0, 1, False, False, 0, 1, 1),
        TransitionRecord(1, 1, 1.0, 2, True, False, 0, 2, 2),
        TransitionRecord(1, 1, 1.0, 2, False, True, 0, 3, 3),
    )
    coverage = compute_coverage(records, discretizer, num_actions=2, config=DPConfig(sampling_checkpoints=(2,)))
    assert coverage.total_transitions == 4
    assert coverage.unique_state_action_pairs == 2
    assert coverage.unique_ordinary_states == 2
    assert coverage.min_visits_per_known_pair == 2
    assert coverage.natural_terminations == 1
    assert coverage.truncations == 1
    assert coverage.checkpoint_coverage[0][0] == 2
    assert 0.0 <= coverage.unsupported_state_percentage <= 100.0
