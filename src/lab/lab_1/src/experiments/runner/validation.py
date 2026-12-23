"""Input validation shared by the episode runner."""

from __future__ import annotations

import numpy as np

from ...contracts import EpisodeSeeds, Policy


def validate_seeds(seeds: EpisodeSeeds) -> None:
    """Require nonnegative integer reset and action seeds."""
    if type(seeds.reset_seed) is not int or seeds.reset_seed < 0:
        raise ValueError("reset_seed must be a nonnegative integer")
    if type(seeds.action_seed) is not int or seeds.action_seed < 0:
        raise ValueError("action_seed must be a nonnegative integer")


def policy_id(policy: Policy) -> str:
    """Return the policy identifier, requiring it to be a nonblank string."""
    identifier = getattr(policy, "policy_id", None)
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("policy must expose a nonblank policy_id")
    return identifier


def fallback_count(policy: Policy) -> int | None:
    """Read optional fallback instrumentation from a policy."""
    count = getattr(policy, "fallback_steps", None)
    if count is None:
        return None
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
        raise ValueError("policy fallback_steps must be a nonnegative integer or None")
    if count < 0:
        raise ValueError("policy fallback_steps must be a nonnegative integer or None")
    return int(count)


def observation_snapshot(observation) -> np.ndarray:
    """Copy an observation and require it to be a finite 1-D numeric array."""
    snapshot = np.asarray(observation).copy()
    if snapshot.ndim != 1 or not np.issubdtype(snapshot.dtype, np.number):
        raise ValueError("observation must be a one-dimensional numeric array")
    if not np.isfinite(snapshot).all():
        raise ValueError("observation must be finite")
    return snapshot
