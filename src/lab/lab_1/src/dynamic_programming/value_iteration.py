"""Value iteration: repeated Bellman optimality backups until convergence."""

from __future__ import annotations

import time

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ..contracts import DPResult, EmpiricalMDP
from ..mdp.empirical_model import validate_empirical_mdp
from .instrumentation import measure_planning
from .operators import greedy_policy_from_values, optimality_backup, optimality_residual


def value_iteration(model: EmpiricalMDP, config: DPConfig) -> DPResult:
    """Solve ``V* = T V*`` and return values, greedy policy and diagnostics.

    Raises:
        ValueError: If the empirical model fails structural validation.
    """
    validation = validate_empirical_mdp(model)
    if not validation.is_valid:
        raise ValueError(f"invalid empirical model: {'; '.join(validation.issues)}")

    with measure_planning() as measurement:
        values = np.zeros(model.num_states + 1, dtype=np.float64)
        residuals: list[float] = []
        backup_count = 0
        edge_evaluation_count = 0
        stop_reason = "MAX_SWEEPS_REACHED"
        sweeps = 0
        known_pairs = int(np.count_nonzero(model.known_action_mask))
        total_edges = int(model.successor_indices.size)

        for sweep in range(config.vi_max_sweeps):
            backup = optimality_backup(model, values, config.gamma)
            backup_count += known_pairs
            edge_evaluation_count += total_edges
            delta = float(np.max(np.abs(backup - values)))
            residuals.append(delta)
            values = backup
            sweeps = sweep + 1
            if delta <= config.vi_tolerance:
                stop_reason = "TOLERANCE_REACHED"
                break
            if time.perf_counter() - measurement.started > config.planning_wall_time_cap_seconds:
                stop_reason = "WALL_TIME_CAP"
                break

        policy = greedy_policy_from_values(model, values, config.gamma)
        backup_count += known_pairs
        edge_evaluation_count += total_edges
        residual = optimality_residual(model, values, config.gamma)
        backup_count += known_pairs
        edge_evaluation_count += total_edges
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
