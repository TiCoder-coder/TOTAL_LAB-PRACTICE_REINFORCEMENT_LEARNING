"""Held-out prediction assessment for an estimated empirical MDP."""

from __future__ import annotations

import numpy as np

from ...contracts import EmpiricalMDP, ModelPredictionReport, SamplingResult


def assess_model_predictions(
    model: EmpiricalMDP,
    heldout_samples: SamplingResult,
) -> ModelPredictionReport:
    """Measure how well the model explains transitions it was not fit on.

    Raises:
        ValueError: If fingerprints disagree or the held-out sample is empty.
    """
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
