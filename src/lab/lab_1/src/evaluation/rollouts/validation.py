"""Consistency checks between planning results, the model and the discretizer."""

from __future__ import annotations

from ...contracts import DPResult, EmpiricalMDP


def validate_dp_result(result: DPResult, model: EmpiricalMDP, algorithm_id: str) -> None:
    """Ensure a DP result was produced by ``algorithm_id`` from ``model``.

    Raises:
        ValueError: On algorithm, model or specification fingerprint mismatch.
    """
    if result.algorithm_id != algorithm_id:
        raise ValueError(f"expected a {algorithm_id} result, got {result.algorithm_id!r}")
    if result.model_fingerprint != model.model_fingerprint:
        raise ValueError(f"{algorithm_id} result was produced from a different empirical model")
    if result.spec_fingerprint != model.spec_fingerprint:
        raise ValueError(f"{algorithm_id} result specification fingerprint mismatch")
