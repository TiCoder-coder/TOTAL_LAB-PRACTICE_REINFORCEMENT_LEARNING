"""Deterministic seed scheduling for the random baseline."""

from __future__ import annotations

import hashlib

import numpy as np

from ....config.baseline_config import BaselineConfig
from ....config.environment_config import EnvironmentConfig
from ...contracts import EpisodeSeeds, SeedSchedule


def stable_identifier(value: str) -> int:
    """Map a string to a stable 32-bit unsigned integer."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def make_seed_schedule(
    environment_config: EnvironmentConfig,
    baseline_config: BaselineConfig,
    env_id: str,
) -> SeedSchedule:
    """Derive one ``(reset, action)`` seed pair per baseline episode."""
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            stable_identifier(baseline_config.seed_stream_name),
            stable_identifier(env_id),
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
