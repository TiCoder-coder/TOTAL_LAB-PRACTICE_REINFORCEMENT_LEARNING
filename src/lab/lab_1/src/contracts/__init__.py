"""Domain contracts for Lab 1, grouped by concern.

The former single ``contracts.py`` module was split so each concern can be
read on its own. This package re-exports every previous public name, so
``from ..contracts import X`` keeps working unchanged.
"""

from .common import Observation, Policy
from .environments import EnvironmentInfo
from .episode import (
    EpisodeResult,
    EpisodeSeeds,
    EpisodeSummary,
    RawTransition,
    SeedSchedule,
    TransitionSink,
)
from .evaluation import ComparisonResult, EvaluationResult
from .mdp import (
    CoverageDiagnostics,
    EmpiricalMDP,
    ModelPredictionReport,
    ModelValidationReport,
    SamplingResult,
    TransitionRecord,
)
from .planning import DPResult, PlanningComparison
from .runtime import (
    BaselineConfig,
    BaselineResult,
    RunMetadata,
    RuntimeReport,
)

__all__ = [
    "BaselineConfig",
    "BaselineResult",
    "ComparisonResult",
    "CoverageDiagnostics",
    "DPResult",
    "EmpiricalMDP",
    "EnvironmentInfo",
    "EpisodeResult",
    "EpisodeSeeds",
    "EpisodeSummary",
    "EvaluationResult",
    "ModelPredictionReport",
    "ModelValidationReport",
    "Observation",
    "PlanningComparison",
    "Policy",
    "RawTransition",
    "RunMetadata",
    "RuntimeReport",
    "SamplingResult",
    "SeedSchedule",
    "TransitionRecord",
    "TransitionSink",
]
