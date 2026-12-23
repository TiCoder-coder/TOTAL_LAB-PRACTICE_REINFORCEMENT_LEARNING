"""Deterministic seed scheduling for transition sampling."""

from __future__ import annotations

import hashlib

import numpy as np

from ....config.dynamic_programming_config import DPConfig
from ....config.environment_config import EnvironmentConfig
from ...contracts import EpisodeSeeds, SeedSchedule


def stable_identifier(value: str) -> int:
    """Map a string to a stable 32-bit unsigned integer."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def build_seed_schedule(
    environment_config: EnvironmentConfig,
    config: DPConfig,
    env_id: str,
    episode_count: int,
) -> SeedSchedule:
    """Derive one ``(reset, action)`` seed pair per episode from the master seed."""
    seed_sequence = np.random.SeedSequence(
        [
            environment_config.master_seed,
            stable_identifier(config.sampling_seed_stream_name),
            stable_identifier(env_id),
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


def episode_budget(episodes_per_environment: int, cap: int) -> int:
    """Return the number of episodes to run, at least enough to hit the cap."""
    if episodes_per_environment <= 0:
        raise ValueError("episodes_per_environment must be positive")
    return max(episodes_per_environment, cap)
