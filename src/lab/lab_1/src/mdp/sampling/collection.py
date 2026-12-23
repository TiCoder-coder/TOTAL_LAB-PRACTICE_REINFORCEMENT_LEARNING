"""Transition collection from environments under a hard sample cap."""

from __future__ import annotations

from datetime import datetime, timezone

from ....config.dynamic_programming_config import DPConfig
from ....config.environment_config import EnvironmentConfig
from ...agents.random_agent import make_random_policy
from ...contracts import RawTransition, RunMetadata, SamplingResult
from ...environments.inspection import get_runtime_report
from ...experiments.episode_runner import run_episodes
from ..discretization import StateDiscretizer
from .coverage import compute_coverage
from .encoding import encode_transitions
from .seeds import build_seed_schedule, episode_budget


class _SampleCapReached(Exception):
    """Raised by the transition sink to stop collection at the hard cap."""


def _run_metadata(
    target_env: str,
    discretizer: StateDiscretizer,
    config: DPConfig,
    schedule,
    cutoff: bool,
) -> RunMetadata:
    runtime_report = get_runtime_report()
    return RunMetadata(
        run_id=f"sampling-{discretizer.fingerprint[:16]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        python_version=runtime_report.python_version,
        library_versions=runtime_report.observed_versions,
        configuration={
            "gamma": config.gamma,
            "sampling_hard_cap": config.sampling_hard_cap,
            "sampling_checkpoints": config.sampling_checkpoints,
            "seed_stream_name": config.sampling_seed_stream_name,
        },
        configuration_fingerprint=config.fingerprint(),
        seed_streams={
            config.sampling_seed_stream_name: tuple(
                seed for seeds in schedule.episode_seeds for seed in (seeds.reset_seed, seeds.action_seed)
            )
        },
        environment_ids=(target_env,),
        execution_status="completed_with_cutoff" if cutoff else "completed",
        stop_reason="sample_cap_reached" if cutoff else "episode_budget_exhausted",
        source_revision=None,
    )


def collect_transitions(
    environment_config: EnvironmentConfig,
    discretizer: StateDiscretizer,
    config: DPConfig,
    env_id: str | None = None,
    episodes_per_environment: int = 100,
) -> SamplingResult:
    """Roll out a random policy and return discretized transitions with coverage."""
    target_env = env_id if env_id is not None else environment_config.env_ids[0]
    episode_count = episode_budget(episodes_per_environment, config.sampling_hard_cap)
    schedule = build_seed_schedule(environment_config, config, target_env, episode_count)
    policy = make_random_policy(2 if target_env == "CartPole-v1" else 3)

    raw: list[RawTransition] = []

    def sink(transition: RawTransition) -> None:
        if len(raw) >= config.sampling_hard_cap:
            raise _SampleCapReached
        raw.append(transition)

    cutoff = False
    try:
        run_episodes(target_env, policy, environment_config, schedule, transition_sink=sink)
    except _SampleCapReached:
        cutoff = True

    records = encode_transitions(raw, discretizer)
    coverage = compute_coverage(records, discretizer, policy.action_count, config)
    metadata = _run_metadata(target_env, discretizer, config, schedule, cutoff)
    return SamplingResult(
        transitions=records,
        coverage=coverage,
        spec_fingerprint=discretizer.fingerprint,
        environment_id=target_env,
        sample_cap=config.sampling_hard_cap,
        collection_cutoff=cutoff,
        run_metadata=metadata,
    )
