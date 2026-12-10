import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.environments.inspection import inspect_environment
from src.lab.lab_1.src.mdp.discretization import (
    build_discretizer,
    describe_discretization,
)
from src.lab.lab_1.src.mdp.specification import describe_cartpole_mdp
from src.lab.lab_1.src.visualization.discretization_plots import plot_discretization


def test_discretization_config_validation_and_fingerprint() -> None:
    cfg1 = DiscretizationConfig()
    cfg2 = DiscretizationConfig()
    assert cfg1.fingerprint() == cfg2.fingerprint()
    with pytest.raises(ValueError):
        DiscretizationConfig(bins=(0, 10, 10, 10))
    with pytest.raises(ValueError):
        DiscretizationConfig(index_order="F")


def test_cartpole_mdp_specification() -> None:
    info = inspect_environment("CartPole-v1", EnvironmentConfig())
    mdp_spec = describe_cartpole_mdp(info, gamma=0.99)
    assert mdp_spec.env_id == "CartPole-v1"
    assert mdp_spec.state_space_is_continuous
    assert len(mdp_spec.state_components) == 4
    assert mdp_spec.action_space_values == (0, 1)


def test_discretizer_indexing_clipping_and_plots() -> None:
    disc = build_discretizer(DiscretizationConfig())
    assert disc.num_states == 10_000
    assert disc.terminal_index == 10_000
    assert disc.flatten((4, 2, 7, 1)) == 4271
    assert disc.unflatten(4271) == (4, 2, 7, 1)

    for flat in (0, 1, 999, 4271, 9999):
        assert disc.flatten(disc.unflatten(flat)) == flat

    idx = disc.encode(np.array([0.0, 0.0, 0.0, 0.0]))
    assert 0 <= idx < disc.num_states

    disc.encode(np.array([10.0, -5.0, 0.0, 0.0]))
    diag = disc.get_clipping_diagnostics()
    assert diag.total_observations == 2
    assert diag.clipped_per_dimension == (1, 1, 0, 0)

    with pytest.raises(ValueError):
        disc.encode(np.array([np.nan, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        disc.encode(np.array([0.0, 0.0]))

    report = describe_discretization(disc)
    assert report.total_value_array_size == 10_001
    fig = plot_discretization(report)
    assert fig is not None
