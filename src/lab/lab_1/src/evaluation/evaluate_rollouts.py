from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ...config.environment_config import EnvironmentConfig
from ...config.evaluation_config import EvaluationConfig
from ..agents.random_agent import make_random_policy
from ..contracts import (
    ComparisonResult,
    DPResult,
    EmpiricalMDP,
    EpisodeResult,
    EpisodeSeeds,
    SeedSchedule,
)
from ..environments.factory import make_environment
from ..environments.inspection import get_runtime_report
from ..experiments.episode_runner import run_episodes
from .metrics import assemble_comparison, summarize_evaluation
from .policy_adapter import DiscretePolicyAdapter, make_dp_policy, policy_fingerprint


def _stable_identifier(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _evaluation_seed_schedule(
    environment_config: EnvironmentConfig,
    evaluation_config: EvaluationConfig,
    policy_id: str,
) -> SeedSchedule:
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            _stable_identifier(evaluation_config.seed_stream_name),
            _stable_identifier(evaluation_config.env_id),
        ]
    )
    generated = seed_sequence.generate_state(
        evaluation_config.episodes_per_policy,
        dtype=np.uint32,
    )
    action_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            _stable_identifier(evaluation_config.action_seed_prefix),
            _stable_identifier(evaluation_config.env_id),
            _stable_identifier(policy_id),
        ]
    )
    action_seeds = action_sequence.generate_state(
        evaluation_config.episodes_per_policy,
        dtype=np.uint32,
    )
    episode_seeds = tuple(
        EpisodeSeeds(reset_seed=int(generated[index]), action_seed=int(action_seeds[index]))
        for index in range(evaluation_config.episodes_per_policy)
    )
    return SeedSchedule(
        environment_id=evaluation_config.env_id,
        policy_id=policy_id,
        stream_name=evaluation_config.seed_stream_name,
        episode_seeds=episode_seeds,
    )


def _seed_fingerprint(schedule: SeedSchedule) -> str:
    payload = [
        (seeds.reset_seed, seeds.action_seed) for seeds in schedule.episode_seeds
    ]
    serialized = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _protocol_fingerprint(
    evaluation_config: EvaluationConfig,
    environment_config: EnvironmentConfig,
    model: EmpiricalMDP,
    vi_result: DPResult,
    pi_result: DPResult,
) -> str:
    payload = {
        "evaluation_config": evaluation_config.fingerprint(),
        "environment": {
            "master_seed": environment_config.master_seed,
            "max_episode_steps": environment_config.max_episode_steps_by_env.get(
                evaluation_config.env_id
            ),
            "render_mode": environment_config.render_mode,
        },
        "model_fingerprint": model.model_fingerprint,
        "spec_fingerprint": model.spec_fingerprint,
        "vi_policy_fingerprint": policy_fingerprint(vi_result),
        "pi_policy_fingerprint": policy_fingerprint(pi_result),
    }
    serialized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _validate_dp_result(result: DPResult, model: EmpiricalMDP, algorithm_id: str) -> None:
    if result.algorithm_id != algorithm_id:
        raise ValueError(f"expected a {algorithm_id} result, got {result.algorithm_id!r}")
    if result.model_fingerprint != model.model_fingerprint:
        raise ValueError(f"{algorithm_id} result was produced from a different empirical model")
    if result.spec_fingerprint != model.spec_fingerprint:
        raise ValueError(f"{algorithm_id} result specification fingerprint mismatch")


def _make_metadata(
    evaluation_config: EvaluationConfig,
    environment_config: EnvironmentConfig,
    schedules: dict[str, SeedSchedule],
) -> object:
    from ..contracts import RunMetadata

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
    protocol_fingerprint = evaluation_config.fingerprint()
    return RunMetadata(
        run_id=f"evaluation-{protocol_fingerprint[:16]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        python_version=runtime_report.python_version,
        library_versions=runtime_report.observed_versions,
        configuration=configuration,
        configuration_fingerprint=protocol_fingerprint,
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


def compare_policies(
    model: EmpiricalMDP,
    vi_result: DPResult,
    pi_result: DPResult,
    discretizer: object,
    environment_config: EnvironmentConfig,
    dp_config: DPConfig,
    evaluation_config: EvaluationConfig,
) -> ComparisonResult:
    if evaluation_config.env_id != "CartPole-v1":
        raise ValueError("Q04E policy comparison is defined for CartPole-v1 only")
    if evaluation_config.env_id not in environment_config.env_ids:
        raise ValueError("evaluation env_id must be configured in EnvironmentConfig")
    if vi_result.gamma != dp_config.gamma or pi_result.gamma != dp_config.gamma:
        raise ValueError("planning results must share the DP configuration gamma")
    if vi_result.spec_fingerprint != discretizer.fingerprint:
        raise ValueError("value iteration result was produced from a different discretizer")
    if pi_result.spec_fingerprint != discretizer.fingerprint:
        raise ValueError("policy iteration result was produced from a different discretizer")
    _validate_dp_result(vi_result, model, "value_iteration")
    _validate_dp_result(pi_result, model, "policy_iteration")

    env = make_environment(evaluation_config.env_id, environment_config)
    try:
        action_count = int(env.action_space.n)
    finally:
        env.close()
    if model.num_actions > action_count:
        raise ValueError("model num_actions exceeds environment action space")
    random_policy_id, vi_policy_id, pi_policy_id = evaluation_config.policy_ids
    random_policy = make_random_policy(action_count, policy_id=random_policy_id)
    vi_policy: DiscretePolicyAdapter = make_dp_policy(
        vi_result,
        model,
        discretizer,
        vi_policy_id,
        action_count,
        evaluation_config.fallback_strategy,
    )
    pi_policy: DiscretePolicyAdapter = make_dp_policy(
        pi_result,
        model,
        discretizer,
        pi_policy_id,
        action_count,
        evaluation_config.fallback_strategy,
    )

    policies = (random_policy, vi_policy, pi_policy)
    schedules = {
        policy.policy_id: _evaluation_seed_schedule(
            environment_config, evaluation_config, policy.policy_id
        )
        for policy in policies
    }

    environments = set()
    evaluations = []
    for policy in policies:
        if policy.policy_id == random_policy_id:
            policy_fp = hashlib.sha256(
                f"random:{action_count}".encode("utf-8")
            ).hexdigest()
        else:
            policy_fp = policy_fingerprint(policy.result)
        schedule = schedules[policy.policy_id]
        episodes: tuple[EpisodeResult, ...] = run_episodes(
            evaluation_config.env_id,
            policy,
            environment_config,
            schedule,
        )
        if policy.policy_id == random_policy_id:
            fallback_decisions: int | None = None
        else:
            fallback_decisions = sum(int(episode.fallback_steps or 0) for episode in episodes)
            if fallback_decisions != int(policy.fallback_steps):
                raise ValueError("fallback step count mismatch between EpisodeResult and adapter")
        for episode in episodes:
            environments.add(episode.env_id)
        environment_fingerprint = hashlib.sha256(
            evaluation_config.env_id.encode("utf-8")
        ).hexdigest()
        evaluations.append(
            summarize_evaluation(
                policy_id=policy.policy_id,
                episodes=episodes,
                fallback_decisions=fallback_decisions,
                evaluation_seed_fingerprint=_seed_fingerprint(schedule),
                environment_fingerprint=environment_fingerprint,
                policy_fingerprint=policy_fp,
                run_metadata=_make_metadata(evaluation_config, environment_config, schedules),
            )
        )

    if len(environments) != 1:
        raise ValueError("all policies must be evaluated in the same environment")

    protocol_fingerprint = _protocol_fingerprint(
        evaluation_config, environment_config, model, vi_result, pi_result
    )
    run_metadata = _make_metadata(evaluation_config, environment_config, schedules)
    return assemble_comparison(
        evaluations,
        environment_id=evaluation_config.env_id,
        evaluation_config_fingerprint=evaluation_config.fingerprint(),
        protocol_fingerprint=protocol_fingerprint,
        run_metadata=run_metadata,
    )
