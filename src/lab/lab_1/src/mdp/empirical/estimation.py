"""Maximum-likelihood estimation of the empirical MDP from sampled transitions."""

from __future__ import annotations

import hashlib

import gymnasium as gym
import numpy as np

from ...contracts import EmpiricalMDP, SamplingResult
from .fingerprint import model_fingerprint


def resolve_action_count(samples: SamplingResult, records: tuple, action_count: int | None) -> int:
    """Determine the action-space size from the argument, metadata, env or sample."""
    if action_count is not None:
        if type(action_count) is not int or action_count <= 0:
            raise ValueError("action_count must be a positive integer")
        return action_count
    meta_cfg = samples.run_metadata.configuration if samples.run_metadata is not None else {}
    if isinstance(meta_cfg, dict) and "action_count" in meta_cfg:
        return int(meta_cfg["action_count"])
    if samples.environment_id:
        try:
            env = gym.make(samples.environment_id)
            try:
                if isinstance(env.action_space, gym.spaces.Discrete):
                    return int(env.action_space.n)
            finally:
                env.close()
        except Exception:
            pass
    return max(record.action_index for record in records) + 1


def estimate_empirical_mdp(
    samples: SamplingResult,
    discretizer,
    action_count: int | None = None,
) -> EmpiricalMDP:
    """Estimate transition probabilities and expected rewards in CSR layout.

    Each visited ``(state, action)`` pair becomes one row; its successors are the
    observed next states with probability ``count / visits`` and reward the mean
    observed reward. Unvisited pairs are marked unknown with ``NaN`` reward.

    Raises:
        ValueError: If the sample fingerprint does not match the discretizer,
            the sample is empty, or indices fall outside the discretizer bounds.
    """
    if samples.spec_fingerprint != discretizer.fingerprint:
        raise ValueError("samples spec_fingerprint does not match discretizer fingerprint")
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    records = samples.transitions
    if not records:
        raise ValueError("samples must contain at least one transition")

    num_actions = resolve_action_count(samples, records, action_count)
    row_count = num_states * num_actions
    states = np.fromiter((record.state_index for record in records), dtype=np.int64, count=len(records))
    actions = np.fromiter((record.action_index for record in records), dtype=np.int64, count=len(records))
    next_states = np.fromiter(
        (record.next_state_index for record in records), dtype=np.int64, count=len(records)
    )
    rewards = np.fromiter((record.reward for record in records), dtype=np.float64, count=len(records))

    if states.min() < 0 or states.max() >= num_states:
        raise ValueError("transition state_index out of discretizer bounds")
    if actions.min() < 0 or actions.max() >= num_actions:
        raise ValueError("transition action_index out of bounds")
    if next_states.min() < 0 or next_states.max() > terminal_index:
        raise ValueError("transition next_state_index out of discretizer bounds")

    row_ids = states * num_actions + actions
    visit_counts = np.bincount(row_ids, minlength=row_count).astype(np.int64)
    reward_sums = np.bincount(row_ids, weights=rewards, minlength=row_count)

    edge_ids = row_ids * (num_states + 1) + next_states
    unique_edges, edge_counts = np.unique(edge_ids, return_counts=True)
    edge_rows = unique_edges // (num_states + 1)
    edge_successors = unique_edges % (num_states + 1)

    edges_per_row = np.bincount(edge_rows, minlength=row_count)
    row_offsets = np.zeros(row_count + 1, dtype=np.int64)
    np.cumsum(edges_per_row, out=row_offsets[1:])

    probabilities = edge_counts.astype(np.float64) / visit_counts[edge_rows]

    known_action_mask = (visit_counts > 0).reshape(num_states, num_actions)
    expected_rewards = np.full(row_count, np.nan, dtype=np.float64)
    known_rows = visit_counts > 0
    expected_rewards[known_rows] = reward_sums[known_rows] / visit_counts[known_rows]
    expected_rewards = expected_rewards.reshape(num_states, num_actions)

    environment_fingerprint = hashlib.sha256(samples.environment_id.encode("utf-8")).hexdigest()
    model_fp = model_fingerprint(
        num_states,
        num_actions,
        terminal_index,
        edge_successors,
        probabilities,
        edge_counts,
        visit_counts,
        expected_rewards,
        samples.spec_fingerprint,
    )

    return EmpiricalMDP(
        num_states=num_states,
        num_actions=num_actions,
        terminal_index=terminal_index,
        row_offsets=row_offsets,
        successor_indices=edge_successors.astype(np.int64),
        probabilities=probabilities,
        transition_counts=edge_counts.astype(np.int64),
        visit_counts=visit_counts.reshape(num_states, num_actions),
        expected_rewards=expected_rewards,
        known_action_mask=known_action_mask,
        spec_fingerprint=samples.spec_fingerprint,
        environment_fingerprint=environment_fingerprint,
        model_fingerprint=model_fp,
        sampling_metadata=samples.run_metadata,
    )
