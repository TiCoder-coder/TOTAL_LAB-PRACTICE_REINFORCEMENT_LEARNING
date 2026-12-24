"""Comparison of value iteration and policy iteration results."""

from __future__ import annotations

import numpy as np

from ...contracts import DPResult, PlanningComparison
from .formatting import format_metric


def compare_planning_results(
    vi_result: DPResult,
    pi_result: DPResult,
    tolerance: float = 1e-6,
) -> PlanningComparison:
    """Đối chiếu kết quả Value Iteration và Policy Iteration trên cùng model và lập bảng chi phí tính toán.

    Args:
        vi_result: DPResult — kết quả value_iteration (Value Iteration).
        pi_result: DPResult — kết quả policy_iteration (Policy Iteration).
        tolerance: float = 1e-6 — ngưỡng chấp nhận khác biệt giá trị tối ưu.

    Workflow:
        1. Kiểm tra hai result có cùng model_fingerprint, spec_fingerprint,
           gamma và cùng shape của values/policy; khác thì raise ValueError để
           không so sánh hai bài toán khác nhau.
        2. Tính max_value_difference = max|vi_result.values - pi_result.values| và
           policy_difference_count = số phần tử policy khác nhau; suy
           agreed_within_tolerance = difference <= tolerance (cho phép hai
           policy khác nhau tại action hòa nhưng value vẫn khớp).
        3. Xác định faster_algorithm bằng cách so planning_time_seconds, không
           suy từ số outer iteration hay số sweep vì đơn vị không tương đương.
        4. Định dạng CPU time và peak RAM (KiB) qua format_metric, rồi dựng
           metrics_table gồm outer iterations, Value Iteration sweeps, inner
           evaluation sweeps, backup computations, successor edge evaluations,
           final optimality residual, wall/CPU time, peak RAM, convergence flag,
           stop reason; mục không áp dụng ghi "NOT_APPLICABLE" thay vì 0.
        5. Đóng gói thành PlanningComparison kèm nguyên hai DPResult gốc.

    Returns:
        PlanningComparison — vi_result: DPResult, pi_result: DPResult,
            max_value_difference: float, policy_difference_count: int,
            agreed_within_tolerance: bool, faster_algorithm: str,
            metrics_table: tuple[tuple[str, str, str], ...].
    """
    if vi_result.model_fingerprint != pi_result.model_fingerprint:
        raise ValueError("planning results must share the same model fingerprint")
    if vi_result.spec_fingerprint != pi_result.spec_fingerprint:
        raise ValueError("planning results must share the same specification fingerprint")
    if vi_result.gamma != pi_result.gamma:
        raise ValueError("planning results must share the same gamma")

    if vi_result.values.shape != pi_result.values.shape:
        raise ValueError("planning results must have matching value array shapes")
    if vi_result.policy.shape != pi_result.policy.shape:
        raise ValueError("planning results must have matching policy array shapes")

    max_value_difference = float(
        np.max(np.abs(vi_result.values - pi_result.values))
    ) if vi_result.values.size else 0.0
    policy_difference_count = int(
        np.count_nonzero(vi_result.policy != pi_result.policy)
    )
    agreed = max_value_difference <= tolerance
    faster = (
        "value_iteration"
        if vi_result.planning_time_seconds <= pi_result.planning_time_seconds
        else "policy_iteration"
    )

    vi_cpu = format_metric(vi_result.cpu_time_seconds)
    pi_cpu = format_metric(pi_result.cpu_time_seconds)
    vi_ram = format_metric(vi_result.peak_memory_bytes / 1024.0 if vi_result.peak_memory_bytes is not None else None, 1)
    pi_ram = format_metric(pi_result.peak_memory_bytes / 1024.0 if pi_result.peak_memory_bytes is not None else None, 1)

    metrics_table = (
        ("outer iterations", "NOT_APPLICABLE", str(pi_result.pi_outer_iterations)),
        ("vi sweeps", str(vi_result.vi_sweeps), "NOT_APPLICABLE"),
        ("inner evaluation sweeps", "NOT_APPLICABLE", str(pi_result.pi_inner_sweeps)),
        ("backup computations", str(vi_result.backup_count), str(pi_result.backup_count)),
        ("successor edge evaluations", str(vi_result.edge_evaluation_count), str(pi_result.edge_evaluation_count)),
        ("final optimality residual", f"{vi_result.final_optimality_residual:.3e}", f"{pi_result.final_optimality_residual:.3e}"),
        ("planning wall time (s)", f"{vi_result.planning_time_seconds:.4f}", f"{pi_result.planning_time_seconds:.4f}"),
        ("planning cpu time (s)", vi_cpu, pi_cpu),
        ("peak traced ram (KiB)", vi_ram, pi_ram),
        ("gpu time", "N/A", "N/A"),
        ("convergence flag", str(vi_result.converged), str(pi_result.converged)),
        ("stop reason", vi_result.stop_reason, pi_result.stop_reason),
    )

    return PlanningComparison(
        vi_result=vi_result,
        pi_result=pi_result,
        max_value_difference=max_value_difference,
        policy_difference_count=policy_difference_count,
        agreed_within_tolerance=agreed,
        faster_algorithm=faster,
        metrics_table=metrics_table,
    )
