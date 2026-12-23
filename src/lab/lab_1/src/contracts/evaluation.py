"""Policy evaluation contracts: per-policy results and cross-policy comparison."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .episode import EpisodeResult, EpisodeSummary
    from .runtime import RunMetadata


@dataclass(frozen=True)
class EvaluationResult:
    policy_id: str
    episodes: tuple[EpisodeResult, ...]
    summary: EpisodeSummary
    fallback_decisions: int | None
    total_decisions: int
    fallback_frequency: float | None
    evaluation_seed_fingerprint: str
    environment_fingerprint: str
    policy_fingerprint: str
    run_metadata: RunMetadata


@dataclass(frozen=True)
class ComparisonResult:
    evaluations: tuple[EvaluationResult, ...]
    metrics_table: tuple[tuple[str, str, str, str], ...]
    comparison_summary: Mapping[str, float]
    protocol_fingerprint: str
    environment_id: str
    evaluation_config_fingerprint: str
    run_metadata: RunMetadata
