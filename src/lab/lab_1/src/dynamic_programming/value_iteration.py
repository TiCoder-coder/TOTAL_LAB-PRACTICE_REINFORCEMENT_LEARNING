from __future__ import annotations

import time

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ..contracts import DPResult, EmpiricalMDP
from .bellman import greedy_policy_from_values, optimality_backup, optimality_residual


def value_iteration(model: EmpiricalMDP, config: DPConfig) -> DPResult:
    started = time.perf_counter()
    values = np.zeros(model.num_states + 1, dtype=np.float64)
    residuals: list[float] = []
    backup_count = 0
    edge_evaluation_count = 0
    stop_reason = "MAX_SWEEPS_REACHED"
    sweeps = 0

    for sweep in range(config.vi_max_sweeps):
        backup = optimality_backup(model, values, config.gamma)
        backup_count += int(np.count_nonzero(model.known_action_mask))
        edge_evaluation_count += int(model.successor_indices.size)
        delta = float(np.max(np.abs(backup - values)))
        residuals.append(delta)
        values = backup
        sweeps = sweep + 1
        if delta <= config.vi_tolerance:
            stop_reason = "TOLERANCE_REACHED"
            break
        if time.perf_counter() - started > config.planning_wall_time_cap_seconds:
            stop_reason = "WALL_TIME_CAP"
            break

    policy = greedy_policy_from_values(model, values, config.gamma)
    residual = optimality_residual(model, values, config.gamma)
    converged = residual <= config.optimality_residual_tolerance

    return DPResult(
        algorithm_id="value_iteration",
        values=values,
        policy=policy,
        converged=converged,
        stop_reason=stop_reason,
        residual_history=np.asarray(residuals, dtype=np.float64),
        final_optimality_residual=residual,
        vi_sweeps=sweeps,
        pi_outer_iterations=None,
        pi_inner_sweeps=None,
        policy_change_history=np.empty(0, dtype=np.int64),
        backup_count=backup_count,
        edge_evaluation_count=edge_evaluation_count,
        planning_time_seconds=time.perf_counter() - started,
        model_fingerprint=model.model_fingerprint,
        spec_fingerprint=model.spec_fingerprint,
        configuration_fingerprint=config.fingerprint(),
        gamma=config.gamma,
    )
