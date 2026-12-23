"""Backward-compatible facade over :mod:`runner`.

Episode execution was split into ``runner/`` so validation, a single episode
and batched runs are readable separately. Existing imports keep working.
"""

from .runner import run_episode, run_episodes

__all__ = ["run_episode", "run_episodes"]
