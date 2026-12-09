from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator

from ..contracts import Observation, Policy


@dataclass(frozen=True)
class RandomPolicy:
    action_count: int
    policy_id: str = "random"

    def __post_init__(self) -> None:
        if type(self.action_count) is not int or self.action_count <= 0:
            raise ValueError("action_count must be a positive integer")
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a nonblank string")

    def __call__(self, observation: Observation, rng: Generator) -> int:
        del observation
        return int(rng.integers(0, self.action_count))


def make_random_policy(action_count: int, *, policy_id: str = "random") -> Policy:
    return RandomPolicy(action_count=action_count, policy_id=policy_id)
