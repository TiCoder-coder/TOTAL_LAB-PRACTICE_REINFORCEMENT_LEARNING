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
    """Giải MDP bằng luân phiên đánh giá policy và cải tiến tham lam (Policy Iteration, Q04D).

    Args:
        model: EmpiricalMDP — model đã ước lượng từ samples.
        config: DPConfig — gamma, pi_evaluation_tolerance, pi_max_inner_sweeps,
            pi_max_outer_iterations, optimality_residual_tolerance,
            planning_wall_time_cap_seconds.

    Workflow:
        1. Gọi validate_empirical_mdp(model); model không hợp lệ → raise ValueError.
        2. Vào measure_planning(), đặt deadline = started + wall-time cap, khởi
           tạo policy = initial_policy(model), values = zeros(N+1), các bộ đếm
           và lịch sử, stop_reason mặc định "MAX_OUTER_ITERATIONS_REACHED".
        3. Lặp tối đa pi_max_outer_iterations:
           - evaluate_policy(model, policy, config, deadline) đánh giá policy
             hiện tại bằng lặp số, trả (values, sweeps, evaluation_converged,
             evaluation_reason); lưu evaluated_policy và cộng số sweep/backup/
             edge tương ứng với số row và cạnh mà policy này dùng.
           - Nếu đánh giá không hội tụ → dừng với evaluation_reason
             ("WALL_TIME_CAP" hoặc "EVALUATION_BUDGET_EXHAUSTED"),
             converged = False; không báo thành công chỉ vì policy không đổi.
           - Cải tiến: greedy_policy_from_values rồi preserve_tied_actions để
             giữ action hòa; cộng counters, đếm changed = số state đổi action
             và ghi vào policy_change_history.
           - Tính optimality_residual(model, values, gamma) và ghi vào
             residual_history để có thể so sánh cùng thước đo với Value Iteration.
           - Nếu changed == 0 → dừng: "POLICY_STABLE" kèm converged = True khi
             residual đạt tolerance, ngược lại "POLICY_STABLE_RESIDUAL_UNMET".
             Nếu hết outer iteration hoặc quá deadline → dừng với lý do tương ứng.
           - Nếu chưa dừng, gán policy = new_policy cho vòng sau.
        4. Tính final_residual = optimality_residual(model, values, gamma) và
           cộng counters cho bước kiểm chứng cuối.
        5. Trả DPResult với policy = evaluated_policy (policy vừa được đánh giá
           đúng với values trả về, bảo đảm values_policy_consistent=True) và
           các field riêng Value Iteration để None.

    Returns:
        DPResult — algorithm_id="policy_iteration", values: NDArray[np.float64]
            (N+1,), policy: NDArray[np.int64] (N+1,), converged: bool,
            stop_reason: str, residual_history: NDArray[np.float64],
            final_optimality_residual: float, pi_outer_iterations: int,
            pi_inner_sweeps: int, policy_change_history: NDArray[np.int64],
            backup_count: int, edge_evaluation_count: int,
            planning_time_seconds: float, cpu_time_seconds: float,
            peak_memory_bytes: int, fingerprints và gamma.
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
