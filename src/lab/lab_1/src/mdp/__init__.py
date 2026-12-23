"""Model-based MDP toolkit: discretization, sampling and empirical estimation.

Each concern is a subpackage. Historical imports such as
``from ..mdp.discretization import build_discretizer`` still resolve because
every subpackage re-exports its previous public names.
"""

from .discretization import (
    ClippingDiagnostics,
    DiscretizationReport,
    DiscretizationSpec,
    StateDiscretizer,
    build_discretizer,
    describe_discretization,
)
from .empirical import (
    assess_model_predictions,
    estimate_empirical_mdp,
    model_fingerprint,
    resolve_action_count,
    validate_empirical_mdp,
)
from .sampling import (
    build_seed_schedule,
    collect_transitions,
    compute_coverage,
    encode_transitions,
    episode_budget,
    stable_identifier,
)

__all__ = [
    "ClippingDiagnostics",
    "DiscretizationReport",
    "DiscretizationSpec",
    "StateDiscretizer",
    "assess_model_predictions",
    "build_discretizer",
    "build_seed_schedule",
    "collect_transitions",
    "compute_coverage",
    "describe_discretization",
    "encode_transitions",
    "episode_budget",
    "estimate_empirical_mdp",
    "model_fingerprint",
    "resolve_action_count",
    "stable_identifier",
    "validate_empirical_mdp",
]
