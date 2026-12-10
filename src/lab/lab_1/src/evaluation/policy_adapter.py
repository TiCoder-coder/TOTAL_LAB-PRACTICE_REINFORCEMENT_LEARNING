from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator

from ..contracts import DPResult, EmpiricalMDP, Observation


@dataclass
class DiscretePolicyAdapter:
    result: DPResult
    model: EmpiricalMDP
    discretizer: object
    policy_id: str
    action_count: int
    fallback_strategy: str = "uniform_random"
    fallback_steps: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.result.model_fingerprint != self.model.model_fingerprint:
            raise ValueError("DP result and empirical model fingerprints do not match")
        if self.result.spec_fingerprint != self.model.spec_fingerprint:
            raise ValueError("DP result and empirical model specification fingerprints do not match")
        if self.discretizer.fingerprint != self.model.spec_fingerprint:
            raise ValueError("Discretizer and empirical model specification fingerprints do not match")
        if self.discretizer.terminal_index != self.model.terminal_index:
            raise ValueError("Discretizer and empirical model terminal indices do not match")
        if self.result.policy.shape != (self.model.num_states + 1,):
            raise ValueError("DP policy array shape is incompatible with the empirical model")
        if type(self.action_count) is not int or self.action_count != self.model.num_actions:
            raise ValueError("action_count must equal the empirical model action count")
        if self.fallback_strategy != "uniform_random":
            raise ValueError("Only the uniform_random fallback strategy is supported")
        ordinary = self.result.policy[: self.model.num_states]
        supported = ordinary >= 0
        states = np.flatnonzero(supported)
        actions = ordinary[supported]
        if np.any(actions >= self.model.num_actions):
            raise ValueError("DP policy contains an action outside the model action range")
        if states.size and not np.all(self.model.known_action_mask[states, actions]):
            raise ValueError("DP policy selects an action the empirical model does not support")

    def __call__(self, observation: Observation, rng: Generator) -> int:
        state_index = self.discretizer.encode_readonly(observation)
        if state_index < 0 or state_index >= self.model.num_states:
            raise ValueError("encoded state index is outside the ordinary state range")
        action = int(self.result.policy[state_index])
        if action >= 0 and self.model.known_action_mask[state_index, action]:
            return action
        self.fallback_steps += 1
        return int(rng.integers(0, self.action_count))


def make_dp_policy(
    result: DPResult,
    model: EmpiricalMDP,
    discretizer: object,
    policy_id: str,
    action_count: int,
    fallback_strategy: str = "uniform_random",
) -> DiscretePolicyAdapter:
    return DiscretePolicyAdapter(
        result=result,
        model=model,
        discretizer=discretizer,
        policy_id=policy_id,
        action_count=action_count,
        fallback_strategy=fallback_strategy,
    )


def policy_fingerprint(result: DPResult) -> str:
    digest = hashlib.sha256()
    digest.update(result.algorithm_id.encode("utf-8"))
    digest.update(np.ascontiguousarray(result.policy).tobytes())
    digest.update(result.model_fingerprint.encode("utf-8"))
    digest.update(result.spec_fingerprint.encode("utf-8"))
    return digest.hexdigest()
