from dataclasses import dataclass

from ..contracts import EnvironmentInfo


@dataclass(frozen=True)
class StateComponentSpec:
    name: str
    meaning: str
    unit: str
    low: float
    high: float


@dataclass(frozen=True)
class MDPSpecification:
    env_id: str
    state_components: tuple[StateComponentSpec, ...]
    state_space_is_continuous: bool
    action_space_values: tuple[int, ...]
    action_descriptions: tuple[str, ...]
    transition_model_note: str
    reward_rule: str
    termination_rule: str
    truncation_rule: str
    planning_gamma: float
    planning_objective: str
    evaluation_objective: str


def describe_cartpole_mdp(info: EnvironmentInfo, gamma: float) -> MDPSpecification:
    if not (0.0 <= gamma < 1.0):
        raise ValueError("gamma must be in [0.0, 1.0)")
    if len(info.observation_shape) != 1 or info.observation_shape[0] != 4:
        raise ValueError("Expected 4-dimensional CartPole observation space")

    meanings = (
        "Cart position",
        "Cart velocity",
        "Pole angle",
        "Pole angular velocity",
    )
    components = tuple(
        StateComponentSpec(
            name=str(info.observation_names[i]),
            meaning=meanings[i],
            unit=str(info.observation_units[i]),
            low=float(info.observation_low[i]),
            high=float(info.observation_high[i]),
        )
        for i in range(4)
    )

    return MDPSpecification(
        env_id=info.env_id,
        state_components=components,
        state_space_is_continuous=True,
        action_space_values=tuple(range(info.action_count)),
        action_descriptions=info.action_descriptions,
        transition_model_note="Simulator dynamics; estimated empirically from samples rather than extracted from internal equations",
        reward_rule=info.reward_rule,
        termination_rule=info.termination_rule,
        truncation_rule=info.truncation_rule,
        planning_gamma=gamma,
        planning_objective=f"Discounted expected return with gamma={gamma}",
        evaluation_objective="Undiscounted episode return in the real environment",
    )
