import numpy as np
import pytest

from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.config.evaluation_config import EvaluationConfig
from src.lab.lab_1.src.contracts import EpisodeSeeds, SeedSchedule
from src.lab.lab_1.src.evaluation.rollouts import (
    evaluation_seed_schedule,
    seed_fingerprint,
    stable_identifier,
)


def test_stable_identifier_is_32_bit_and_deterministic() -> None:
    value = stable_identifier("evaluation")
    assert 0 <= value < 2**32
    assert value == stable_identifier("evaluation")
    assert value != stable_identifier("validation")


def test_evaluation_seed_schedule_shape_and_reproducibility() -> None:
    env_config = EnvironmentConfig()
    eval_config = EvaluationConfig(episodes_per_policy=8)
    first = evaluation_seed_schedule(env_config, eval_config, "random")
    second = evaluation_seed_schedule(env_config, eval_config, "random")
    assert isinstance(first, SeedSchedule)
    assert len(first.episode_seeds) == 8
    assert first == second
    assert first.policy_id == "random"
    assert first.stream_name == eval_config.seed_stream_name
    for seeds in first.episode_seeds:
        assert isinstance(seeds, EpisodeSeeds)
        assert 0 <= seeds.reset_seed < 2**32
        assert 0 <= seeds.action_seed < 2**32


def test_reset_seeds_shared_across_policies_but_action_seeds_differ() -> None:
    env_config = EnvironmentConfig()
    eval_config = EvaluationConfig(episodes_per_policy=4)
    random_schedule = evaluation_seed_schedule(env_config, eval_config, "random")
    greedy_schedule = evaluation_seed_schedule(env_config, eval_config, "value_iteration")
    assert [s.reset_seed for s in random_schedule.episode_seeds] == [
        s.reset_seed for s in greedy_schedule.episode_seeds
    ]
    assert [s.action_seed for s in random_schedule.episode_seeds] != [
        s.action_seed for s in greedy_schedule.episode_seeds
    ]


def test_seed_fingerprint_tracks_seed_changes() -> None:
    schedule = SeedSchedule(
        environment_id="CartPole-v1",
        policy_id="random",
        stream_name="evaluation",
        episode_seeds=(EpisodeSeeds(1, 2), EpisodeSeeds(3, 4)),
    )
    same = SeedSchedule(
        environment_id="CartPole-v1",
        policy_id="random",
        stream_name="evaluation",
        episode_seeds=(EpisodeSeeds(1, 2), EpisodeSeeds(3, 4)),
    )
    changed = SeedSchedule(
        environment_id="CartPole-v1",
        policy_id="random",
        stream_name="evaluation",
        episode_seeds=(EpisodeSeeds(1, 2), EpisodeSeeds(3, 5)),
    )
    assert seed_fingerprint(schedule) == seed_fingerprint(same)
    assert seed_fingerprint(schedule) != seed_fingerprint(changed)
    assert len(seed_fingerprint(schedule)) == 64


def test_action_seed_depends_on_policy_identifier_hash() -> None:
    env_config = EnvironmentConfig(master_seed=7)
    eval_config = EvaluationConfig(episodes_per_policy=2)
    a = evaluation_seed_schedule(env_config, eval_config, "policy_iteration")
    b = evaluation_seed_schedule(env_config, eval_config, "policy_iteration")
    assert np.array_equal(
        [s.action_seed for s in a.episode_seeds],
        [s.action_seed for s in b.episode_seeds],
    )
    with pytest.raises(Exception):
        evaluation_seed_schedule(env_config, EvaluationConfig(episodes_per_policy=1), "random")
