"""Coverage diagnostics over the collected transition sample."""

from __future__ import annotations

import numpy as np

from ....config.dynamic_programming_config import DPConfig
from ...contracts import CoverageDiagnostics, TransitionRecord
from ..discretization import StateDiscretizer


def compute_coverage(
    records: tuple[TransitionRecord, ...],
    discretizer: StateDiscretizer,
    num_actions: int,
    config: DPConfig,
) -> CoverageDiagnostics:
    """Summarize how much of the state-action space the sample explored."""
    num_states = discretizer.num_states
    terminal_index = discretizer.terminal_index
    states = np.fromiter((record.state_index for record in records), dtype=np.int64, count=len(records))
    actions = np.fromiter((record.action_index for record in records), dtype=np.int64, count=len(records))
    next_states = np.fromiter(
        (record.next_state_index for record in records), dtype=np.int64, count=len(records)
    )
    pair_ids = states * num_actions + actions
    edge_ids = pair_ids * (num_states + 1) + next_states

    unique_pairs, pair_visit_counts = np.unique(pair_ids, return_counts=True)
    ordinary_states = states[states < terminal_index]
    supported_states = int(np.unique(unique_pairs // num_actions).size)
    unsupported_percentage = 100.0 * (num_states - supported_states) / num_states

    checkpoint_coverage = []
    for checkpoint in config.sampling_checkpoints:
        limit = min(checkpoint, len(records))
        window_states = states[:limit]
        window_ordinary = window_states[window_states < terminal_index]
        checkpoint_coverage.append(
            (
                limit,
                int(np.unique(window_ordinary).size),
                int(np.unique(pair_ids[:limit]).size),
                int(np.unique(edge_ids[:limit]).size),
            )
        )

    clipping = discretizer.get_clipping_diagnostics()
    return CoverageDiagnostics(
        total_transitions=len(records),
        unique_ordinary_states=int(np.unique(ordinary_states).size),
        unique_state_action_pairs=int(unique_pairs.size),
        successor_edges=int(np.unique(edge_ids).size),
        min_visits_per_known_pair=int(pair_visit_counts.min()),
        median_visits_per_known_pair=float(np.median(pair_visit_counts)),
        max_visits_per_known_pair=int(pair_visit_counts.max()),
        natural_terminations=sum(1 for record in records if record.terminated),
        truncations=sum(1 for record in records if record.truncated and not record.terminated),
        clipped_per_dimension=clipping.clipped_per_dimension,
        clipping_rate_per_dimension=clipping.clipping_rate_per_dimension,
        unsupported_state_percentage=unsupported_percentage,
        checkpoint_coverage=tuple(checkpoint_coverage),
    )
