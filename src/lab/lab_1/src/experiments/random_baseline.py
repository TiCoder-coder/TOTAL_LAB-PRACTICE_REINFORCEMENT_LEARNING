from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, TypeAlias

import numpy as np

from ...config.baseline_config import BaselineConfig
from ...config.environment_config import EnvironmentConfig
from ..agents.random_agent import make_random_policy
from ..contracts import BaselineResult, EpisodeSeeds, RunMetadata, SeedSchedule
from ..environments.inspection import collect_environment_infos, get_runtime_report
from ..evaluation.metrics import rolling_mean, summarize_episodes
from .episode_runner import run_episodes

MappingLike: TypeAlias = dict[str, Any]


def _stable_identifier(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _make_seed_schedule(
    environment_config: EnvironmentConfig,
    baseline_config: BaselineConfig,
    env_id: str,
) -> SeedSchedule:
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            _stable_identifier(baseline_config.seed_stream_name),
            _stable_identifier(env_id),
        ]
    )
    generated = seed_sequence.generate_state(
        2 * baseline_config.episodes_per_environment,
        dtype=np.uint32,
    )
    episode_seeds = tuple(
        EpisodeSeeds(
            reset_seed=int(generated[index]),
            action_seed=int(generated[index + 1]),
        )
        for index in range(0, len(generated), 2)
    )
    return SeedSchedule(
        environment_id=env_id,
        policy_id=baseline_config.policy_id,
        stream_name=baseline_config.seed_stream_name,
        episode_seeds=episode_seeds,
    )


def _configuration_payload(
    environment_config: EnvironmentConfig,
    baseline_config: BaselineConfig,
) -> dict[str, Any]:
    return {
        "environment": {
            "env_ids": environment_config.env_ids,
            "render_mode": environment_config.render_mode,
            "master_seed": environment_config.master_seed,
            "max_episode_steps_by_env": dict(environment_config.max_episode_steps_by_env),
            "environment_kwargs": {
                env_id: dict(options)
                for env_id, options in environment_config.environment_kwargs.items()
            },
            "expected_versions": dict(environment_config.expected_versions),
        },
        "baseline": {
            "episodes_per_environment": baseline_config.episodes_per_environment,
            "rolling_window": baseline_config.rolling_window,
            "seed_stream_name": baseline_config.seed_stream_name,
            "policy_id": baseline_config.policy_id,
        },
    }


def _fingerprint(configuration: MappingLike) -> str:
    serialized = json.dumps(configuration, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def run_random_baseline(
    environment_config: EnvironmentConfig,
    config: BaselineConfig,
) -> BaselineResult:
    configuration = _configuration_payload(environment_config, config)
    configuration_fingerprint = _fingerprint(configuration)
    runtime_report = get_runtime_report()
    environment_infos = collect_environment_infos(environment_config)
    all_results = []
    seed_stream_values: list[int] = []

    for info in environment_infos:
        policy = make_random_policy(info.action_count, policy_id=config.policy_id)
        schedule = _make_seed_schedule(environment_config, config, info.env_id)
        seed_stream_values.extend(
            seed
            for episode_seeds in schedule.episode_seeds
            for seed in (episode_seeds.reset_seed, episode_seeds.action_seed)
        )
        all_results.extend(
            run_episodes(
                info.env_id,
                policy,
                environment_config,
                schedule,
            )
        )

    results_by_environment = {
        env_id: tuple(result for result in all_results if result.env_id == env_id)
        for env_id in environment_config.env_ids
    }
    summaries = {
        env_id: summarize_episodes(episodes)
        for env_id, episodes in results_by_environment.items()
    }
    rolling_means = {
        env_id: rolling_mean(
            np.asarray([episode.episode_return for episode in episodes], dtype=np.float64),
            config.rolling_window,
        )
        for env_id, episodes in results_by_environment.items()
    }
    metadata = RunMetadata(
        run_id=f"random-baseline-{configuration_fingerprint[:16]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        python_version=runtime_report.python_version,
        library_versions=runtime_report.observed_versions,
        configuration=configuration,
        configuration_fingerprint=configuration_fingerprint,
        seed_streams={config.seed_stream_name: tuple(seed_stream_values)},
        environment_ids=environment_config.env_ids,
        execution_status="completed",
        stop_reason=None,
        source_revision=None,
    )
    return BaselineResult(
        episodes=tuple(all_results),
        summaries=summaries,
        rolling_means=rolling_means,
        config_fingerprint=configuration_fingerprint,
        run_metadata=metadata,
    )
