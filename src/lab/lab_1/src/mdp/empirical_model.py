from __future__ import annotations

import hashlib

import gymnasium as gym
import numpy as np

from ..contracts import (
    EmpiricalMDP,
    ModelPredictionReport,
    ModelValidationReport,
    SamplingResult,
)


def _fingerprint(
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


def _resolve_action_count(samples: SamplingResult, records: tuple, action_count: int | None) -> int:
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
    if samples.spec_fingerprint != discretizer.fingerprint:
        raise ValueError("samples spec_fingerprint does not match discretizer fingerprint")
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    records = samples.transitions
    if not records:
        raise ValueError("samples must contain at least one transition")

    num_actions = _resolve_action_count(samples, records, action_count)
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
    model_fingerprint = _fingerprint(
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
        model_fingerprint=model_fingerprint,
        sampling_metadata=samples.run_metadata,
    )


def validate_empirical_mdp(model: EmpiricalMDP) -> ModelValidationReport:
    issues: list[str] = []
    if model.num_states <= 0 or model.num_actions <= 0:
        return ModelValidationReport(
            is_valid=False,
            known_row_count=0,
            unknown_row_count=0,
            max_row_sum_error=0.0,
            count_conservation_error=0,
            issues=("num_states and num_actions must be positive",),
        )

    row_count = model.num_states * model.num_actions

    if model.terminal_index != model.num_states:
        issues.append("terminal_index must equal num_states")
    if model.row_offsets.ndim != 1 or model.row_offsets.shape != (row_count + 1,) or model.row_offsets.size == 0:
        issues.append("row_offsets shape mismatch")
        return ModelValidationReport(
            is_valid=False,
            known_row_count=0,
            unknown_row_count=row_count,
            max_row_sum_error=0.0,
            count_conservation_error=0,
            issues=tuple(issues),
        )
    if model.successor_indices.ndim != 1 or model.probabilities.shape != model.successor_indices.shape or model.transition_counts.shape != model.successor_indices.shape:
        issues.append("edge arrays shape mismatch")
        return ModelValidationReport(
            is_valid=False,
            known_row_count=0,
            unknown_row_count=row_count,
            max_row_sum_error=0.0,
            count_conservation_error=0,
            issues=tuple(issues),
        )
    if model.row_offsets[0] != 0 or model.row_offsets[-1] != model.successor_indices.size:
        issues.append("row_offsets boundaries inconsistent with edge arrays")
    if np.any(np.diff(model.row_offsets) < 0):
        issues.append("row_offsets must be nondecreasing")
    if model.successor_indices.size and (
        model.successor_indices.min() < 0 or model.successor_indices.max() > model.terminal_index
    ):
        issues.append("successor index out of range")
    if model.visit_counts.shape != (model.num_states, model.num_actions):
        issues.append("visit_counts shape mismatch")
    if model.expected_rewards.shape != (model.num_states, model.num_actions):
        issues.append("expected_rewards shape mismatch")
    if model.known_action_mask.shape != (model.num_states, model.num_actions):
        issues.append("known_action_mask shape mismatch")

    if issues:
        return ModelValidationReport(
            is_valid=False,
            known_row_count=0,
            unknown_row_count=row_count,
            max_row_sum_error=0.0,
            count_conservation_error=0,
            issues=tuple(issues),
        )

    if not np.array_equal(model.known_action_mask, model.visit_counts > 0):
        issues.append("known_action_mask inconsistent with visit_counts")

    edge_row_counts = np.diff(model.row_offsets)
    non_empty_rows = edge_row_counts > 0
    row_transition_sums = np.zeros(row_count, dtype=np.int64)
    if np.any(non_empty_rows):
        row_transition_sums[non_empty_rows] = np.add.reduceat(
            model.transition_counts, model.row_offsets[:-1][non_empty_rows]
        )
    flat_visits = model.visit_counts.ravel()
    per_row_diff = np.abs(row_transition_sums - flat_visits)
    count_conservation_error = int(np.sum(per_row_diff))
    if np.any(per_row_diff != 0):
        issues.append("per-state-action transition counts must sum to visit counts")
    if int(edge_row_counts.sum()) != int(model.transition_counts.size):
        issues.append("row_offsets must cover every stored edge exactly once")
    if np.any(model.probabilities < 0.0) or not np.all(np.isfinite(model.probabilities)):
        issues.append("probabilities must be finite and nonnegative")

    row_sums = np.add.reduceat(
        model.probabilities, model.row_offsets[:-1][non_empty_rows]
    ) if np.any(non_empty_rows) else np.empty(0)
    max_row_sum_error = float(np.max(np.abs(row_sums - 1.0))) if row_sums.size else 0.0
    if max_row_sum_error > 1e-9:
        issues.append("known rows must sum to one")

    known_row_count = int(np.count_nonzero(non_empty_rows))
    unknown_row_count = int(row_count - known_row_count)
    known_rewards = model.expected_rewards[model.known_action_mask]
    if known_rewards.size and not np.all(np.isfinite(known_rewards)):
        issues.append("expected rewards must be finite for known pairs")
    if np.any(np.isfinite(model.expected_rewards[~model.known_action_mask])):
        issues.append("unknown pairs must not carry a reward estimate")

    return ModelValidationReport(
        is_valid=not issues,
        known_row_count=known_row_count,
        unknown_row_count=unknown_row_count,
        max_row_sum_error=max_row_sum_error,
        count_conservation_error=count_conservation_error,
        issues=tuple(issues),
    )


def assess_model_predictions(
    model: EmpiricalMDP,
    heldout_samples: SamplingResult,
) -> ModelPredictionReport:
    if heldout_samples.spec_fingerprint != model.spec_fingerprint:
        raise ValueError("heldout_samples spec_fingerprint does not match model spec_fingerprint")
    records = heldout_samples.transitions
    if not records:
        raise ValueError("heldout_samples must contain at least one transition")

    num_actions = model.num_actions
    covered_pairs = 0
    successor_hits = 0
    assigned_probabilities: list[float] = []
    reward_errors: list[float] = []
    unsupported: list[str] = []

    for record in records:
        if record.state_index >= model.num_states or record.action_index >= num_actions:
            unsupported.append(f"pair({record.state_index},{record.action_index}):out_of_range")
            continue
        if not model.known_action_mask[record.state_index, record.action_index]:
            unsupported.append(f"pair({record.state_index},{record.action_index}):unknown")
            continue

        covered_pairs += 1
        row = record.state_index * num_actions + record.action_index
        start = int(model.row_offsets[row])
        stop = int(model.row_offsets[row + 1])
        successors = model.successor_indices[start:stop]
        positions = np.flatnonzero(successors == record.next_state_index)
        if positions.size:
            successor_hits += 1
            assigned_probabilities.append(float(model.probabilities[start + positions[0]]))
        else:
            assigned_probabilities.append(0.0)
            unsupported.append(
                f"pair({record.state_index},{record.action_index}):successor({record.next_state_index})"
            )
        reward_errors.append(
            abs(float(model.expected_rewards[record.state_index, record.action_index]) - record.reward)
        )

    total = len(records)
    return ModelPredictionReport(
        heldout_transitions=total,
        covered_pairs=covered_pairs,
        covered_pair_rate=covered_pairs / total,
        successor_support_hits=successor_hits,
        successor_support_rate=(successor_hits / covered_pairs) if covered_pairs else 0.0,
        mean_assigned_probability=(
            float(np.mean(assigned_probabilities)) if assigned_probabilities else 0.0
        ),
        mean_reward_absolute_error=float(np.mean(reward_errors)) if reward_errors else 0.0,
        unsupported_observations=tuple(unsupported),
    )
