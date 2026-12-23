import dataclasses
import importlib

import numpy as np
import pytest

import src.lab.lab_1.src.contracts as contracts
from src.lab.lab_1.src.contracts import (
    BaselineConfig,
    EpisodeSeeds,
    EpisodeSummary,
    Observation,
    Policy,
    RunMetadata,
    SeedSchedule,
)

EXPECTED_PUBLIC_NAMES = {
    "BaselineConfig",
    "BaselineResult",
    "ComparisonResult",
    "CoverageDiagnostics",
    "DPResult",
    "EmpiricalMDP",
    "EnvironmentInfo",
    "EpisodeResult",
    "EpisodeSeeds",
    "EpisodeSummary",
    "EvaluationResult",
    "ModelPredictionReport",
    "ModelValidationReport",
    "Observation",
    "PlanningComparison",
    "Policy",
    "RawTransition",
    "RunMetadata",
    "RuntimeReport",
    "SamplingResult",
    "SeedSchedule",
    "TransitionRecord",
    "TransitionSink",
}


def test_package_reexports_the_documented_public_surface() -> None:
    assert EXPECTED_PUBLIC_NAMES.issubset(set(contracts.__all__))
    for name in EXPECTED_PUBLIC_NAMES:
        assert hasattr(contracts, name), name


def test_contracts_are_frozen_dataclasses() -> None:
    seeds = EpisodeSeeds(reset_seed=1, action_seed=2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        seeds.reset_seed = 3
    schedule = SeedSchedule(
        environment_id="CartPole-v1",
        policy_id="random",
        stream_name="sampling",
        episode_seeds=(seeds,),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        schedule.policy_id = "greedy"


def test_episode_seeds_equality_and_hash() -> None:
    a = EpisodeSeeds(reset_seed=1, action_seed=2)
    b = EpisodeSeeds(reset_seed=1, action_seed=2)
    assert a == b
    assert len({a, b}) == 1


def test_baseline_config_validates_episode_count_and_window() -> None:
    config = BaselineConfig()
    assert config.episodes_per_environment == 100
    with pytest.raises(ValueError):
        BaselineConfig(episodes_per_environment=1)
    with pytest.raises(ValueError):
        BaselineConfig(rolling_window=0)
    with pytest.raises(ValueError):
        BaselineConfig(seed_stream_name="   ")
    with pytest.raises(ValueError):
        BaselineConfig(policy_id="")


def test_episode_summary_is_a_plain_value_object() -> None:
    summary = EpisodeSummary(
        episode_count=3,
        mean_return=10.0,
        std_return=1.0,
        median_return=10.0,
        min_return=9.0,
        max_return=11.0,
        mean_length=50.0,
        std_length=2.0,
        min_length=48,
        max_length=52,
    )
    assert dataclasses.asdict(summary)["episode_count"] == 3


def test_policy_protocol_is_runtime_checkable_shape() -> None:
    class Greedy:
        policy_id = "greedy"

        def __call__(self, observation, rng) -> int:
            return 0

    policy = Greedy()
    assert policy.policy_id == "greedy"
    assert policy(np.zeros(4), np.random.default_rng(0)) == 0
    assert Policy is contracts.Policy


def test_observation_alias_importable() -> None:
    assert Observation is contracts.Observation


def test_submodules_remain_importable_for_backward_compatibility() -> None:
    for module in ("common", "episode", "mdp", "runtime", "planning", "evaluation", "environments"):
        imported = importlib.import_module(f"src.lab.lab_1.src.contracts.{module}")
        assert imported.__name__.endswith(module)


def test_run_metadata_carries_traceability_fields() -> None:
    metadata = RunMetadata(
        run_id="run",
        timestamp="2026-12-23T00:00:00+00:00",
        python_version="3.14.8",
        library_versions={"numpy": "2.5.5"},
        configuration={"gamma": 0.99},
        configuration_fingerprint="cfg",
        seed_streams={"sampling": (1, 2)},
        environment_ids=("CartPole-v1",),
        execution_status="completed",
        stop_reason=None,
        source_revision="abc",
    )
    assert metadata.environment_ids == ("CartPole-v1",)
    assert metadata.seed_streams["sampling"] == (1, 2)
