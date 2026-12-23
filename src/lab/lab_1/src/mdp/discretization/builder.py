"""Construction and description of discretizers from configuration."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from ....config.discretization_config import DiscretizationConfig
from .spec import DiscretizationReport, DiscretizationSpec
from .state_discretizer import StateDiscretizer


def build_discretizer(config: DiscretizationConfig) -> StateDiscretizer:
    """Build a :class:`StateDiscretizer` and its fingerprint from config."""
    edges_list = []
    for (low, high), n_bins in zip(config.ranges, config.bins):
        dim_edges = np.linspace(low, high, n_bins + 1, dtype=np.float64)
        if not np.all(np.isfinite(dim_edges)) or np.any(np.diff(dim_edges) <= 0.0):
            raise ValueError("Generated bin edges must be finite and strictly increasing")
        edges_list.append(dim_edges)

    num_states = int(math.prod(config.bins))
    payload = json.dumps(
        {
            "dimension_names": config.dimension_names,
            "units": config.units,
            "bins": config.bins,
            "edges": [e.tolist() for e in edges_list],
            "index_order": config.index_order,
            "overflow_strategy": config.overflow_strategy,
            "schema_version": config.schema_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    fp = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    spec = DiscretizationSpec(
        dimension_names=config.dimension_names,
        units=config.units,
        bins=config.bins,
        edges=(edges_list[0], edges_list[1], edges_list[2], edges_list[3]),
        index_order=config.index_order,
        overflow_strategy=config.overflow_strategy,
        num_states=num_states,
        terminal_index=num_states,
        schema_version=config.schema_version,
        fingerprint=fp,
    )
    return StateDiscretizer(spec)


def describe_discretization(discretizer: StateDiscretizer) -> DiscretizationReport:
    """Summarize bin widths and state cardinality for reporting."""
    spec = discretizer.spec
    widths = tuple(float(e[1] - e[0]) for e in spec.edges)
    comparison = tuple((b, b**4) for b in (5, 10, 20))
    return DiscretizationReport(
        spec=spec,
        bin_widths=(widths[0], widths[1], widths[2], widths[3]),
        total_value_array_size=spec.num_states + 1,
        cardinality_comparison=comparison,
    )
