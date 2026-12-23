"""State discretization: grid spec, encoder, builder and report.

Split from a single module so the data contract, the encoder state machine and
the construction logic can be read independently. Public names are unchanged.
"""

from .builder import build_discretizer, describe_discretization
from .spec import ClippingDiagnostics, DiscretizationReport, DiscretizationSpec
from .state_discretizer import StateDiscretizer

__all__ = [
    "ClippingDiagnostics",
    "DiscretizationReport",
    "DiscretizationSpec",
    "StateDiscretizer",
    "build_discretizer",
    "describe_discretization",
]
