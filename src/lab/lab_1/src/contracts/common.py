"""Shared aliases and protocols used across contract modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeAlias

if TYPE_CHECKING:
    import numpy as np
    from numpy.random import Generator
    from numpy.typing import NDArray

    from .episode import RawTransition

Observation: TypeAlias = "NDArray[np.floating[Any]]"


class Policy(Protocol):
    """Callable policy mapping an observation to an integer action."""

    policy_id: str

    def __call__(self, observation: Observation, rng: Generator) -> int:
        ...
