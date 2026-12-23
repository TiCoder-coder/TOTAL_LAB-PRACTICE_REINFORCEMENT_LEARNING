"""Runtime version reporting against the pinned requirements."""

from __future__ import annotations

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..contracts import RuntimeReport

_REQUIREMENTS_PATH = Path(__file__).resolve().parents[2] / "requirements.txt"


def get_runtime_report() -> RuntimeReport:
    """Compare installed library versions against exact pins in requirements.txt.

    Raises:
        ValueError: If a requirements line is not an exact ``name==version`` pin.
    """
    expected_versions = {}
    for line in _REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement:
            continue
        name, separator, expected_version = requirement.partition("==")
        if not separator or not name.strip() or not expected_version.strip():
            raise ValueError(f"Expected an exact version pin in {_REQUIREMENTS_PATH}: {line!r}")
        expected_versions[name.strip()] = expected_version.strip()

    observed_versions = {}
    for name in expected_versions:
        try:
            observed_versions[name] = version(name)
        except PackageNotFoundError:
            observed_versions[name] = None

    return RuntimeReport(
        python_version=platform.python_version(),
        python_executable=sys.executable,
        expected_versions=expected_versions,
        observed_versions=observed_versions,
        version_mismatches=tuple(
            name for name, expected in expected_versions.items()
            if observed_versions[name] != expected
        ),
    )
