"""Gymnasium environment access and introspection.

``inspection`` re-exports the public inspection API, while ``metadata`` holds
the per-environment descriptive registry and ``runtime`` the version report.
"""

from .factory import make_environment
from .inspection import collect_environment_infos, inspect_environment
from .metadata import (
    ENVIRONMENT_METADATA,
    EnvironmentMetadata,
    describe_environment,
)
from .runtime import get_runtime_report

__all__ = [
    "ENVIRONMENT_METADATA",
    "EnvironmentMetadata",
    "collect_environment_infos",
    "describe_environment",
    "get_runtime_report",
    "inspect_environment",
    "make_environment",
]
