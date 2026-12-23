"""End-to-end comparison of the random baseline and the two DP solvers."""

from __future__ import annotations

import hashlib

from ....config.dynamic_programming_config import DPConfig
from ....config.environment_config import EnvironmentConfig
from ....config.evaluation_config import EvaluationConfig
from ...agents.random_agent import make_random_policy
from ...contracts import ComparisonResult, DPResult, EmpiricalMDP, EpisodeResult
from ...environments.factory import make_environment
from ...experiments.episode_runner import run_episodes
from ..metrics import assemble_comparison, summarize_evaluation
from ..policy_adapter import DiscretePolicyAdapter, make_dp_policy, policy_fingerprint
from .metadata import make_metadata
from .protocol import (
    evaluation_seed_schedule,
    protocol_fingerprint,
    seed_fingerprint,
)
from .validation import validate_dp_result


def compare_policies(
    model: EmpiricalMDP,
    vi_result: DPResult,
    pi_result: DPResult,
    discretizer: object,
    environment_config: EnvironmentConfig,
    dp_config: DPConfig,
    evaluation_config: EvaluationConfig,
) -> ComparisonResult:
    """Evaluate the random baseline, VI policy and PI policy on the same seeds.

    Raises:
        ValueError: If the environment is not CartPole-v1, the planning results
            do not belong to the given model/discretizer/gamma, or the model
            exceeds the environment action space.
    """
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
    validate_dp_result(vi_result, model, "value_iteration")
    validate_dp_result(pi_result, model, "policy_iteration")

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
        policy.policy_id: evaluation_seed_schedule(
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
                evaluation_seed_fingerprint=seed_fingerprint(schedule),
                environment_fingerprint=environment_fingerprint,
                policy_fingerprint=policy_fp,
                run_metadata=make_metadata(evaluation_config, environment_config, schedules),
            )
        )

    if len(environments) != 1:
        raise ValueError("all policies must be evaluated in the same environment")

    protocol_fp = protocol_fingerprint(
        evaluation_config, environment_config, model, vi_result, pi_result
    )
    run_metadata = make_metadata(evaluation_config, environment_config, schedules)
    return assemble_comparison(
        evaluations,
        environment_id=evaluation_config.env_id,
        evaluation_config_fingerprint=evaluation_config.fingerprint(),
        protocol_fingerprint=protocol_fp,
        run_metadata=run_metadata,
    )
