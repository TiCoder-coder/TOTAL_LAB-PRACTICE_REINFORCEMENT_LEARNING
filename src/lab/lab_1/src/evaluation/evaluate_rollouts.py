"""Backward-compatible facade over :mod:`rollouts`.

The rollout comparison was split into ``rollouts/`` so protocol, validation,
metadata and orchestration are readable separately. This module re-exports the
previous public name so existing imports keep working.
"""

from .rollouts import compare_policies

__all__ = ["compare_policies"]
