"""Seed scheduling and fingerprints for the policy comparison protocol."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from ....config.dynamic_programming_config import DPConfig
from ....config.environment_config import EnvironmentConfig
from ....config.evaluation_config import EvaluationConfig
from ...contracts import DPResult, EmpiricalMDP, EpisodeSeeds, SeedSchedule
from ..policy_adapter import policy_fingerprint


def stable_identifier(value: str) -> int:
    """Map a string to a stable 32-bit unsigned integer."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def evaluation_seed_schedule(
    environment_config: EnvironmentConfig,
    evaluation_config: EvaluationConfig,
    policy_id: str,
) -> SeedSchedule:
    """Derive reset and action seeds per episode for one policy."""
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            stable_identifier(evaluation_config.seed_stream_name),
            stable_identifier(evaluation_config.env_id),
        ]
    )
    generated = seed_sequence.generate_state(
        evaluation_config.episodes_per_policy,
        dtype=np.uint32,
    )
    action_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            stable_identifier(evaluation_config.action_seed_prefix),
            stable_identifier(evaluation_config.env_id),
            stable_identifier(policy_id),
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


def seed_fingerprint(schedule: SeedSchedule) -> str:
    """Hash a schedule's seeds so runs can be compared by reproducibility."""
    payload = [
        (seeds.reset_seed, seeds.action_seed) for seeds in schedule.episode_seeds
    ]
    serialized = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def protocol_fingerprint(
    evaluation_config: EvaluationConfig,
    environment_config: EnvironmentConfig,
    model: EmpiricalMDP,
    vi_result: DPResult,
    pi_result: DPResult,
) -> str:
    """Hash everything that defines the comparison protocol."""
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
