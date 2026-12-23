import numpy as np
import pytest

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.src.mdp.discretization import (
    ClippingDiagnostics,
    DiscretizationReport,
    DiscretizationSpec,
    StateDiscretizer,
    build_discretizer,
    describe_discretization,
)
from src.lab.lab_1.src.mdp.discretization.spec import DiscretizationSpec as SpecModule


def test_build_discretizer_produces_expected_cardinality() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(4, 5, 6, 7)))
    assert isinstance(discretizer, StateDiscretizer)
    assert discretizer.num_states == 4 * 5 * 6 * 7
    assert discretizer.terminal_index == discretizer.num_states
    assert discretizer.spec.bins == (4, 5, 6, 7)
    assert len(discretizer.spec.edges) == 4
    for edges in discretizer.spec.edges:
        assert np.all(np.diff(edges) > 0.0)


def test_fingerprint_is_deterministic_and_config_sensitive() -> None:
    a = build_discretizer(DiscretizationConfig())
    b = build_discretizer(DiscretizationConfig())
    c = build_discretizer(DiscretizationConfig(bins=(5, 10, 10, 10)))
    assert a.fingerprint == b.fingerprint
    assert a.fingerprint != c.fingerprint


def test_flatten_unflatten_roundtrip() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(3, 4, 5, 6)))
    for flat in (0, 1, 17, 123, discretizer.num_states - 1):
        assert discretizer.flatten(discretizer.unflatten(flat)) == flat
    with pytest.raises(ValueError):
        discretizer.unflatten(discretizer.num_states)
    with pytest.raises(ValueError):
        discretizer.flatten((1, 2, 3))


def test_flatten_rejects_out_of_bounds_bin() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(2, 2, 2, 2)))
    with pytest.raises(ValueError):
        discretizer.flatten((0, 0, 0, 2))
    with pytest.raises(ValueError):
        discretizer.flatten((-1, 0, 0, 0))


def test_encode_clips_and_reports_diagnostics() -> None:
    discretizer = build_discretizer(DiscretizationConfig())
    high = np.asarray(discretizer.spec.edges[0][-1] + 100.0)
    observation = np.array([high, 100.0, 0.0, 0.0], dtype=np.float64)
    index = discretizer.encode(observation)
    assert 0 <= index < discretizer.num_states
    diag = discretizer.get_clipping_diagnostics()
    assert isinstance(diag, ClippingDiagnostics)
    assert diag.total_observations == 1
    assert diag.clipped_per_dimension[0] == 1
    assert diag.clipped_per_dimension[1] == 1
    assert diag.clipped_per_dimension[2] == 0
    assert diag.clipping_rate_per_dimension[0] == pytest.approx(1.0)


def test_encode_readonly_does_not_touch_counters() -> None:
    discretizer = build_discretizer(DiscretizationConfig())
    discretizer.encode_readonly(np.zeros(4))
    diag = discretizer.get_clipping_diagnostics()
    assert diag.total_observations == 0


def test_encode_rejects_invalid_observations() -> None:
    discretizer = build_discretizer(DiscretizationConfig())
    with pytest.raises(ValueError):
        discretizer.encode(np.array([np.nan, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        discretizer.encode(np.zeros(3))
    with pytest.raises(ValueError):
        discretizer.encode_readonly(np.zeros(2))


def test_describe_discretization_report() -> None:
    discretizer = build_discretizer(DiscretizationConfig(bins=(5, 5, 5, 5)))
    report = describe_discretization(discretizer)
    assert isinstance(report, DiscretizationReport)
    assert report.total_value_array_size == 626
    assert len(report.bin_widths) == 4
    assert report.cardinality_comparison[0][0] == 5


def test_spec_module_identity() -> None:
    assert DiscretizationSpec is SpecModule
    discretizer = build_discretizer(DiscretizationConfig())
    assert isinstance(discretizer.spec, DiscretizationSpec)
