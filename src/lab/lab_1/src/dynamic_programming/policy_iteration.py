from __future__ import annotations

import time

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ..contracts import DPResult, EmpiricalMDP
from .bellman import (
    action_values,
    greedy_policy_from_values,
    optimality_residual,
    policy_backup,
)


def _initial_policy(model: EmpiricalMDP) -> np.ndarray:
    policy = np.full(model.num_states + 1, -1, dtype=np.int64)
    for state in range(model.num_states):
        supported = np.flatnonzero(model.known_action_mask[state])
        if supported.size:
            policy[state] = int(supported[0])
    return policy


def _evaluate_policy(
    model: EmpiricalMDP,
    policy: np.ndarray,
    config: DPConfig,
    deadline: float,
) -> tuple[np.ndarray, int, bool, str]:
    values = np.zeros(model.num_states + 1, dtype=np.float64)
    sweeps = 0
    for _ in range(config.pi_max_inner_sweeps):
        backup = policy_backup(model, values, policy, config.gamma)
        sweeps += 1
        delta = float(np.max(np.abs(backup - values)))
        values = backup
        if delta <= config.pi_evaluation_tolerance:
            return values, sweeps, True, "EVALUATION_CONVERGED"
        if time.perf_counter() > deadline:
            return values, sweeps, False, "WALL_TIME_CAP"
    return values, sweeps, False, "EVALUATION_BUDGET_EXHAUSTED"


def _preserve_tied_actions(
    model: EmpiricalMDP,
    values: np.ndarray,
    current_policy: np.ndarray,
    greedy_policy: np.ndarray,
    gamma: float,
    tolerance: float = 1e-12,
) -> np.ndarray:
    q_values = action_values(model, values, gamma)
    stabilized = greedy_policy.copy()
    for state in range(model.num_states):
        action = int(current_policy[state])
        if action < 0 or not model.known_action_mask[state, action]:
            continue
        best = float(np.max(q_values[state]))
        if float(q_values[state, action]) >= best - tolerance:
            stabilized[state] = action
    return stabilized


def policy_iteration(model: EmpiricalMDP, config: DPConfig) -> DPResult:
    started = time.perf_counter()
    deadline = started + config.planning_wall_time_cap_seconds
    policy = _initial_policy(model)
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
        values, sweeps, evaluation_converged, evaluation_reason = _evaluate_policy(
            model, policy, config, deadline
        )
        total_inner_sweeps += sweeps
        backup_count += sweeps * int(np.count_nonzero(policy[: model.num_states] >= 0))
        edge_evaluation_count += sweeps * int(model.successor_indices.size)

        if not evaluation_converged:
            stop_reason = evaluation_reason
            break

        new_policy = greedy_policy_from_values(model, values, config.gamma)
        new_policy = _preserve_tied_actions(model, values, policy, new_policy, config.gamma)
        changed = int(np.count_nonzero(new_policy != policy))
        policy_changes.append(changed)
        policy = new_policy

        residual = optimality_residual(model, values, config.gamma)
        residuals.append(residual)

        if changed == 0:
            if residual <= config.optimality_residual_tolerance:
                converged = True
                stop_reason = "POLICY_STABLE"
            else:
                stop_reason = "POLICY_STABLE_RESIDUAL_UNMET"
            break

        if time.perf_counter() > deadline:
            stop_reason = "WALL_TIME_CAP"
            break

    final_residual = optimality_residual(model, values, config.gamma)
    return DPResult(
        algorithm_id="policy_iteration",
        values=values,
        policy=policy,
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
        planning_time_seconds=time.perf_counter() - started,
        model_fingerprint=model.model_fingerprint,
        spec_fingerprint=model.spec_fingerprint,
        configuration_fingerprint=config.fingerprint(),
        gamma=config.gamma,
    )
