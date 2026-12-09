from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class EnvironmentConfig:
    env_ids: tuple[str, ...] = ("CartPole-v1", "MountainCar-v0")
    render_mode: Literal["human", "rgb_array"] | None = None
    master_seed: int = 42
    max_episode_steps_by_env: Mapping[str, int] = field(
        default_factory=lambda: {"CartPole-v1": 500, "MountainCar-v0": 200}
    )
    environment_kwargs: Mapping[str, Mapping[str, object]] = field(
        default_factory=lambda: {"MountainCar-v0": {"goal_velocity": 0.0}}
    )
    expected_versions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'")

        if type(self.master_seed) is not int or self.master_seed < 0:
            raise ValueError("master_seed must be a nonnegative integer")

        for env_id, max_steps in self.max_episode_steps_by_env.items():
            if type(max_steps) is not int or max_steps <= 0:
                raise ValueError(
                    f"max_episode_steps_by_env[{env_id!r}] must be a positive integer"
                )
