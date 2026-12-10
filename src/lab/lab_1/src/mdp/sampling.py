from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ...config.environment_config import EnvironmentConfig
from ..agents.random_agent import make_random_policy
from ..contracts import (
    CoverageDiagnostics,
    EpisodeSeeds,
    RawTransition,
    RunMetadata,
    SamplingResult,
    SeedSchedule,
    TransitionRecord,
)
from ..environments.inspection import get_runtime_report
from ..experiments.episode_runner import run_episodes
from ..mdp.discretization import StateDiscretizer


class _SampleCapReached(Exception):
    pass


def _stable_identifier(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _build_seed_schedule(
    environment_config: EnvironmentConfig,
    config: DPConfig,
    env_id: str,
    episode_count: int,
) -> SeedSchedule:
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            _stable_identifier(config.sampling_seed_stream_name),
            _stable_identifier(env_id),
        ]
    )
    generated = seed_sequence.generate_state(2 * episode_count, dtype=np.uint32)
    episode_seeds = tuple(
        EpisodeSeeds(reset_seed=int(generated[index]), action_seed=int(generated[index + 1]))
        for index in range(0, len(generated), 2)
    )
    return SeedSchedule(
        environment_id=env_id,
        policy_id="random",
        stream_name=config.sampling_seed_stream_name,
        episode_seeds=episode_seeds,
    )


def _episode_budget(episodes_per_environment: int, cap: int) -> int:
    if episodes_per_environment <= 0:
        raise ValueError("episodes_per_environment must be positive")
    return max(episodes_per_environment, cap)


def _encode_transitions(
    raw: list[RawTransition],
    discretizer: StateDiscretizer,
) -> tuple[TransitionRecord, ...]:
    terminal_index = discretizer.terminal_index
    records = []
    for sample_id, transition in enumerate(raw):
        state_index = discretizer.encode(transition.observation)
        if transition.terminated:
            next_state_index = terminal_index
        else:
            next_state_index = discretizer.encode(transition.next_observation)
        records.append(
            TransitionRecord(
                state_index=state_index,
                action_index=transition.action,
                reward=transition.reward,
                next_state_index=next_state_index,
                terminated=transition.terminated,
                truncated=transition.truncated,
                episode_index=transition.episode_index,
                step_index=transition.step_index,
                sample_id=sample_id,
            )
        )
    return tuple(records)


def _coverage(
    records: tuple[TransitionRecord, ...],
    discretizer: StateDiscretizer,
    num_actions: int,
    config: DPConfig,
) -> CoverageDiagnostics:
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    states = np.fromiter((record.state_index for record in records), dtype=np.int64, count=len(records))
    actions = np.fromiter((record.action_index for record in records), dtype=np.int64, count=len(records))
    next_states = np.fromiter(
        (record.next_state_index for record in records), dtype=np.int64, count=len(records)
    )
    pair_ids = states * num_actions + actions
    edge_ids = pair_ids * (num_states + 1) + next_states

    unique_pairs, pair_visit_counts = np.unique(pair_ids, return_counts=True)
    ordinary_states = states[states < terminal_index]
    supported_states = int(np.unique(unique_pairs // num_actions).size)
    unsupported_percentage = 100.0 * (num_states - supported_states) / num_states

    checkpoint_coverage = []
    for checkpoint in config.sampling_checkpoints:
        limit = min(checkpoint, len(records))
        window_states = states[:limit]
        window_ordinary = window_states[window_states < terminal_index]
        checkpoint_coverage.append(
            (
                limit,
                int(np.unique(window_ordinary).size),
                int(np.unique(pair_ids[:limit]).size),
                int(np.unique(edge_ids[:limit]).size),
            )
        )

    clipping = discretizer.get_clipping_diagnostics()
    return CoverageDiagnostics(
        total_transitions=len(records),
        unique_ordinary_states=int(np.unique(ordinary_states).size),
        unique_state_action_pairs=int(unique_pairs.size),
        successor_edges=int(np.unique(edge_ids).size),
        min_visits_per_known_pair=int(pair_visit_counts.min()),
        median_visits_per_known_pair=float(np.median(pair_visit_counts)),
        max_visits_per_known_pair=int(pair_visit_counts.max()),
        natural_terminations=sum(1 for record in records if record.terminated),
        truncations=sum(1 for record in records if record.truncated and not record.terminated),
        clipped_per_dimension=clipping.clipped_per_dimension,
        clipping_rate_per_dimension=clipping.clipping_rate_per_dimension,
        unsupported_state_percentage=unsupported_percentage,
        checkpoint_coverage=tuple(checkpoint_coverage),
    )


def collect_transitions(
    environment_config: EnvironmentConfig,
    discretizer: StateDiscretizer,
    config: DPConfig,
    env_id: str | None = None,
    episodes_per_environment: int = 100,
) -> SamplingResult:
    target_env = env_id if env_id is not None else environment_config.env_ids[0]
    episode_count = _episode_budget(episodes_per_environment, config.sampling_hard_cap)
    schedule = _build_seed_schedule(environment_config, config, target_env, episode_count)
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

    records = _encode_transitions(raw, discretizer)
    coverage = _coverage(records, discretizer, policy.action_count, config)
    runtime_report = get_runtime_report()
    metadata = RunMetadata(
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
    return SamplingResult(
        transitions=records,
        coverage=coverage,
        spec_fingerprint=discretizer.fingerprint,
        environment_id=target_env,
        sample_cap=config.sampling_hard_cap,
        collection_cutoff=cutoff,
        run_metadata=metadata,
    )
