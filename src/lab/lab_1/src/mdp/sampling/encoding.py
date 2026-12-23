"""Conversion of raw environment transitions into discretized records."""

from __future__ import annotations

from ...contracts import RawTransition, TransitionRecord
from ..discretization import StateDiscretizer


def encode_transitions(
    raw: list[RawTransition],
    discretizer: StateDiscretizer,
) -> tuple[TransitionRecord, ...]:
    """Discretize observations and map terminated transitions to the terminal index."""
    terminal_index = discretizer.terminal_index
    records = []
    for sample_id, transition in enumerate(raw):
        state_index = discretizer.encode(transition.observation)
        if transition.terminated:
            next_state_index = terminal_index
        else:
            next_state_index = discretizer.encode(transition.next_observation)
        records.append(
            TransitionRecord(
                state_index=state_index,
                action_index=transition.action,
                reward=transition.reward,
                next_state_index=next_state_index,
                terminated=transition.terminated,
                truncated=transition.truncated,
                episode_index=transition.episode_index,
                step_index=transition.step_index,
                sample_id=sample_id,
            )
        )
    return tuple(records)
