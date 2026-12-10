from dataclasses import asdict, dataclass
import hashlib
import json


@dataclass(frozen=True)
class EvaluationConfig:
    env_id: str = "CartPole-v1"
    episodes_per_policy: int = 100
    seed_stream_name: str = "evaluation"
    action_seed_prefix: str = "evaluation-action"
    policy_ids: tuple[str, str, str] = ("random", "value_iteration", "policy_iteration")
    fallback_strategy: str = "uniform_random"
    rolling_window: int = 10
    comparison_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.env_id, str) or not self.env_id.strip():
            raise ValueError("env_id must be a nonblank string")
        if type(self.episodes_per_policy) is not int or self.episodes_per_policy < 2:
            raise ValueError(
                "episodes_per_policy must be an integer of at least 2 for sample standard deviation"
            )
        for name, value in (
            ("seed_stream_name", self.seed_stream_name),
            ("action_seed_prefix", self.action_seed_prefix),
            ("fallback_strategy", self.fallback_strategy),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonblank string")
        if len(self.policy_ids) != 3 or len(set(self.policy_ids)) != 3:
            raise ValueError("policy_ids must contain three distinct policy identities")
        if type(self.rolling_window) is not int or self.rolling_window <= 0:
            raise ValueError("rolling_window must be a positive integer")
        if self.rolling_window > self.episodes_per_policy:
            raise ValueError("rolling_window must not exceed episodes_per_policy")
        if not self.comparison_tolerance > 0.0:
            raise ValueError("comparison_tolerance must be positive")

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
