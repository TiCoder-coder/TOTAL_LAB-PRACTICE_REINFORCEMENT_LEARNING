"""Policy evaluation by iterative application of the Bellman policy backup."""

from __future__ import annotations

import time

import numpy as np

from ...config.dynamic_programming_config import DPConfig
from ..contracts import EmpiricalMDP
from .operators import policy_backup


def evaluate_policy(
    model: EmpiricalMDP,
    policy: np.ndarray,
    config: DPConfig,
    deadline: float,
) -> tuple[np.ndarray, int, bool, str]:
    """Iterate ``V <- T_pi V`` until convergence, the deadline, or the sweep budget.

    Returns:
        ``(values, sweeps, converged, stop_reason)``.
    """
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
