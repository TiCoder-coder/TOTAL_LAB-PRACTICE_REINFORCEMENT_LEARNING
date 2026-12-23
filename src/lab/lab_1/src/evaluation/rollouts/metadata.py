"""Run metadata assembly for policy comparison."""

from __future__ import annotations

from datetime import datetime, timezone

from ....config.environment_config import EnvironmentConfig
from ....config.evaluation_config import EvaluationConfig
from ...contracts import RunMetadata, SeedSchedule
from ...environments.inspection import get_runtime_report


def make_metadata(
    evaluation_config: EvaluationConfig,
    environment_config: EnvironmentConfig,
    schedules: dict[str, SeedSchedule],
) -> RunMetadata:
    """Describe the configuration and seed streams of a comparison run."""
    runtime_report = get_runtime_report()
    configuration = {
        "evaluation": {
            "env_id": evaluation_config.env_id,
            "episodes_per_policy": evaluation_config.episodes_per_policy,
            "seed_stream_name": evaluation_config.seed_stream_name,
            "action_seed_prefix": evaluation_config.action_seed_prefix,
            "policy_ids": list(evaluation_config.policy_ids),
            "fallback_strategy": evaluation_config.fallback_strategy,
            "rolling_window": evaluation_config.rolling_window,
            "comparison_tolerance": evaluation_config.comparison_tolerance,
        },
        "environment": {
            "master_seed": environment_config.master_seed,
            "render_mode": environment_config.render_mode,
            "max_episode_steps_by_env": dict(environment_config.max_episode_steps_by_env),
            "environment_kwargs": {
                env_id: dict(options)
                for env_id, options in environment_config.environment_kwargs.items()
            },
        },
    }
    protocol_fp = evaluation_config.fingerprint()
    return RunMetadata(
        run_id=f"evaluation-{protocol_fp[:16]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        python_version=runtime_report.python_version,
        library_versions=runtime_report.observed_versions,
        configuration=configuration,
        configuration_fingerprint=protocol_fp,
        seed_streams={
            policy_id: tuple(
                seed for seeds in schedule.episode_seeds for seed in (seeds.reset_seed, seeds.action_seed)
            )
            for policy_id, schedule in schedules.items()
        },
        environment_ids=(evaluation_config.env_id,),
        execution_status="completed",
        stop_reason=None,
        source_revision=None,
    )
