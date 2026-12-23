"""Policy iteration: alternate exact policy evaluation and greedy improvement."""

from __future__ import annotations

import time

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ..contracts import DPResult, EmpiricalMDP
from ..mdp.empirical_model import validate_empirical_mdp
from .instrumentation import measure_planning
from .operators import greedy_policy_from_values, optimality_residual
from .policy_evaluation import evaluate_policy
from .policy_improvement import (
    initial_policy,
    policy_edge_count,
    preserve_tied_actions,
)


def policy_iteration(model: EmpiricalMDP, config: DPConfig) -> DPResult:
    """Solve the MDP by policy evaluation followed by greedy improvement.

    Raises:
        ValueError: If the empirical model fails structural validation.
    """
    validation = validate_empirical_mdp(model)
    if not validation.is_valid:
        raise ValueError(f"invalid empirical model: {'; '.join(validation.issues)}")

    with measure_planning() as measurement:
        deadline = measurement.started + config.planning_wall_time_cap_seconds
        known_pairs = int(np.count_nonzero(model.known_action_mask))
        total_edges = int(model.successor_indices.size)

        policy = initial_policy(model)
        evaluated_policy = policy
        residuals: list[float] = []
        policy_changes: list[int] = []
        total_inner_sweeps = 0
        outer_iterations = 0
        backup_count = 0
        edge_evaluation_count = 0
        stop_reason = "MAX_OUTER_ITERATIONS_REACHED"
        values = np.zeros(model.num_states + 1, dtype=np.float64)
        converged = False

        for outer in range(config.pi_max_outer_iterations):
            outer_iterations = outer + 1
            values, sweeps, evaluation_converged, evaluation_reason = evaluate_policy(
                model, policy, config, deadline
            )
            evaluated_policy = policy
            total_inner_sweeps += sweeps
            backup_count += sweeps * int(np.count_nonzero(policy[: model.num_states] >= 0))
            edge_evaluation_count += sweeps * policy_edge_count(model, policy)

            if not evaluation_converged:
                stop_reason = evaluation_reason
                break

            new_policy = greedy_policy_from_values(model, values, config.gamma)
            new_policy = preserve_tied_actions(model, values, policy, new_policy, config.gamma)
            backup_count += known_pairs
            edge_evaluation_count += total_edges
            changed = int(np.count_nonzero(new_policy != policy))
            policy_changes.append(changed)

            residual = optimality_residual(model, values, config.gamma)
            backup_count += known_pairs
            edge_evaluation_count += total_edges
            residuals.append(residual)

            if changed == 0:
                if residual <= config.optimality_residual_tolerance:
                    converged = True
                    stop_reason = "POLICY_STABLE"
                else:
                    stop_reason = "POLICY_STABLE_RESIDUAL_UNMET"
                break

            if outer == config.pi_max_outer_iterations - 1:
                stop_reason = "MAX_OUTER_ITERATIONS_REACHED"
                break

            if time.perf_counter() > deadline:
                stop_reason = "WALL_TIME_CAP"
                break

            policy = new_policy

        final_residual = optimality_residual(model, values, config.gamma)
        backup_count += known_pairs
        edge_evaluation_count += total_edges

    return DPResult(
        algorithm_id="policy_iteration",
        values=values,
        policy=evaluated_policy,
        converged=converged,
        stop_reason=stop_reason,
        residual_history=np.asarray(residuals, dtype=np.float64),
        final_optimality_residual=final_residual,
        vi_sweeps=None,
        pi_outer_iterations=outer_iterations,
        pi_inner_sweeps=total_inner_sweeps,
        policy_change_history=np.asarray(policy_changes, dtype=np.int64),
        backup_count=backup_count,
        edge_evaluation_count=edge_evaluation_count,
        planning_time_seconds=measurement.wall_time_seconds,
        model_fingerprint=model.model_fingerprint,
        spec_fingerprint=model.spec_fingerprint,
        configuration_fingerprint=config.fingerprint(),
        gamma=config.gamma,
        cpu_time_seconds=measurement.cpu_time_seconds,
        peak_memory_bytes=measurement.peak_memory_bytes,
        gpu_time_seconds=None,
        values_policy_consistent=True,
    )
