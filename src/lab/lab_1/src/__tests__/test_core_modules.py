import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.lab.lab_1.config.baseline_config import BaselineConfig
from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.agents.random_agent import RandomPolicy, make_random_policy
from src.lab.lab_1.src.contracts import EpisodeSeeds, SeedSchedule
from src.lab.lab_1.src.environments.factory import make_environment
from src.lab.lab_1.src.environments.inspection import (
    collect_environment_infos,
    get_runtime_report,
    inspect_environment,
)
from src.lab.lab_1.src.experiments.episode_runner import run_episode, run_episodes
from src.lab.lab_1.src.experiments.random_baseline import run_random_baseline


def test_environment_config_validation_and_defaults() -> None:
    config = EnvironmentConfig()
    assert config.env_ids == ("CartPole-v1", "MountainCar-v0")
    assert config.max_episode_steps_by_env["CartPole-v1"] == 500
    with pytest.raises(ValueError):
        EnvironmentConfig(render_mode="invalid")
    with pytest.raises(ValueError):
        EnvironmentConfig(master_seed=-1)
    with pytest.raises(ValueError):
        EnvironmentConfig(max_episode_steps_by_env={"CartPole-v1": 0})


def test_make_environment_validates_id_and_options() -> None:
    config = EnvironmentConfig(env_ids=("CartPole-v1",))
    env = make_environment("CartPole-v1", config)
    try:
        assert env.spec.max_episode_steps == 500
    finally:
        env.close()

    with pytest.raises(ValueError):
        make_environment("MountainCar-v0", config)
    with pytest.raises(ValueError):
        make_environment(
            "CartPole-v1",
            EnvironmentConfig(
                env_ids=("CartPole-v1",),
                environment_kwargs={"CartPole-v1": {"render_mode": None}},
            ),
        )


def test_environment_inspection_metadata() -> None:
    config = EnvironmentConfig()
    infos = collect_environment_infos(config)
    assert len(infos) == 2
    cartpole = inspect_environment("CartPole-v1", config)
    assert cartpole.observation_shape == (4,)
    assert cartpole.action_count == 2
    assert cartpole.max_episode_steps == 500
    mountaincar = inspect_environment("MountainCar-v0", config)
    assert mountaincar.observation_shape == (2,)
    assert mountaincar.action_count == 3

    runtime = get_runtime_report()
    assert runtime.expected_versions
    assert runtime.python_version
    assert isinstance(runtime.version_mismatches, tuple)


def test_random_policy_contract() -> None:
    policy = make_random_policy(2)
    assert isinstance(policy, RandomPolicy)
    assert policy.policy_id == "random"
    rng = np.random.default_rng(0)
    actions = {policy(np.zeros(4), rng) for _ in range(50)}
    assert actions <= {0, 1}
    with pytest.raises(ValueError):
        RandomPolicy(action_count=0)
    with pytest.raises(ValueError):
        RandomPolicy(action_count=2, policy_id="  ")


def test_run_episode_and_seed_schedule_validation() -> None:
    config = EnvironmentConfig(env_ids=("CartPole-v1",))
    env = make_environment("CartPole-v1", config)
    policy = make_random_policy(2)
    try:
        result = run_episode(env, policy, EpisodeSeeds(reset_seed=1, action_seed=2), 0)
    finally:
        env.close()
    assert result.episode_length > 0
    assert result.policy_id == "random"
    assert result.terminated or result.truncated

    schedule = SeedSchedule(
        environment_id="CartPole-v1",
        policy_id="random",
        stream_name="unit",
        episode_seeds=(EpisodeSeeds(1, 2), EpisodeSeeds(3, 4)),
    )
    episodes = run_episodes("CartPole-v1", policy, config, schedule)
    assert len(episodes) == 2
    assert [episode.episode_index for episode in episodes] == [0, 1]

    wrong_policy = SeedSchedule("CartPole-v1", "other", "unit", (EpisodeSeeds(1, 2),))
    with pytest.raises(ValueError):
        run_episodes("CartPole-v1", policy, config, wrong_policy)


def test_random_baseline_fingerprint_is_deterministic() -> None:
    config = EnvironmentConfig(env_ids=("CartPole-v1",))
    baseline_config = BaselineConfig(episodes_per_environment=2, rolling_window=2)
    first = run_random_baseline(config, baseline_config)
    second = run_random_baseline(config, baseline_config)
    assert first.config_fingerprint == second.config_fingerprint
    assert set(first.summaries) == {"CartPole-v1"}
    assert first.rolling_means["CartPole-v1"].shape == (2,)
    assert first.run_metadata.configuration_fingerprint == first.config_fingerprint
