"""Backward-compatible facade over :mod:`baseline`.

The random baseline was split into ``baseline/`` so seed scheduling and
execution are readable separately. Existing imports keep working.
"""

from .baseline import run_random_baseline

__all__ = ["run_random_baseline"]
