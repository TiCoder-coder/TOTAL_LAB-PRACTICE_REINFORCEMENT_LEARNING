"""Model fingerprinting for the empirical MDP."""

from __future__ import annotations

import hashlib

import numpy as np


def model_fingerprint(
    num_states: int,
    num_actions: int,
    terminal_index: int,
    successor_indices: np.ndarray,
    probabilities: np.ndarray,
    transition_counts: np.ndarray,
    visit_counts: np.ndarray,
    expected_rewards: np.ndarray,
    spec_fingerprint: str,
) -> str:
    """Hash the model contents so two estimates can be compared by identity.

    NaNs in ``expected_rewards`` (unknown pairs) are normalized so that an
    otherwise identical estimate always yields the same fingerprint.
    """
    digest = hashlib.sha256()
    digest.update(np.asarray([num_states, num_actions, terminal_index], dtype=np.int64).tobytes())
    for array in (
        successor_indices,
        probabilities,
        transition_counts,
        visit_counts,
        np.nan_to_num(expected_rewards, nan=-1e9),
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(spec_fingerprint.encode("utf-8"))
    return digest.hexdigest()
