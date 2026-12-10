from __future__ import annotations

import hashlib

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
    spec_fingerprint: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([num_states, num_actions, terminal_index], dtype=np.int64).tobytes())
    for array in (
        successor_indices,
        probabilities,
        transition_counts,
        visit_counts,
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(spec_fingerprint.encode("utf-8"))
    return digest.hexdigest()


def estimate_empirical_mdp(
    samples: SamplingResult,
    discretizer,
) -> EmpiricalMDP:
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    records = samples.transitions
    if not records:
        raise ValueError("samples must contain at least one transition")

    num_actions = max(record.action_index for record in records) + 1
    row_count = num_states * num_actions
    states = np.fromiter((record.state_index for record in records), dtype=np.int64, count=len(records))
    actions = np.fromiter((record.action_index for record in records), dtype=np.int64, count=len(records))
    next_states = np.fromiter(
        (record.next_state_index for record in records), dtype=np.int64, count=len(records)
    )
    rewards = np.fromiter((record.reward for record in records), dtype=np.float64, count=len(records))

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
    row_count = model.num_states * model.num_actions

    if model.terminal_index != model.num_states:
        issues.append("terminal_index must equal num_states")
    if model.row_offsets.shape != (row_count + 1,):
        issues.append("row_offsets shape mismatch")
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
    if model.known_action_mask.shape != model.visit_counts.shape:
        issues.append("known_action_mask shape mismatch")
    if not np.array_equal(model.known_action_mask, model.visit_counts > 0):
        issues.append("known_action_mask inconsistent with visit_counts")

    edge_row_counts = np.diff(model.row_offsets)
    count_conservation_error = int(
        abs(int(model.transition_counts.sum()) - int(model.visit_counts.sum()))
    )
    if count_conservation_error != 0:
        issues.append("transition counts must sum to total visit counts")
    if int(edge_row_counts.sum()) != int(model.transition_counts.size):
        issues.append("row_offsets must cover every stored edge exactly once")
    if np.any(model.probabilities < 0.0) or not np.all(np.isfinite(model.probabilities)):
        issues.append("probabilities must be finite and nonnegative")

    row_sums = np.add.reduceat(
        model.probabilities, model.row_offsets[:-1][edge_row_counts > 0]
    ) if np.any(edge_row_counts > 0) else np.empty(0)
    max_row_sum_error = float(np.max(np.abs(row_sums - 1.0))) if row_sums.size else 0.0
    if max_row_sum_error > 1e-9:
        issues.append("known rows must sum to one")

    known_row_count = int(np.count_nonzero(edge_row_counts))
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
