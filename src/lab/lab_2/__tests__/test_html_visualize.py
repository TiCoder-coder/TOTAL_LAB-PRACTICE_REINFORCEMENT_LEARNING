from html.parser import HTMLParser
from pathlib import Path

from src.lab.lab_2.config.experiment_config import ExperimentConfig, build_seed_schedule
from src.lab.lab_2.src.environments.factory import inspect_env, make_env
from src.lab.lab_2.src.html_visualize import render_runtime, render_environment


def test_runtime_escapes_values_and_shows_complete_configuration():
    config = ExperimentConfig()
    result = render_runtime({"python": "3.11", "gymnasium": "<script>alert(1)</script>"}, config, build_seed_schedule(0, 3), Path("/tmp/<test>"))
    assert "<script>" not in result
    assert "&lt;script&gt;" in result
    assert "&lt;test&gt;" in result
    assert "bootstrap_on_timeout" in result and "20000" in result
    assert 'scope="col"' in result and "linear-gradient" in result


def test_environment_renders_actual_map_and_transition_values():
    env = make_env(ExperimentConfig())
    try:
        metadata = inspect_env(env)
    finally:
        env.close()
    rows = [{"seed": 11, "state": 0, "action": 1, "requested_direction": "down", "next_state": 4, "reward": 0.0, "terminated": False, "truncated": False}]
    result = render_environment(metadata, rows)
    assert result.count('title="State ') == metadata.n_states
    assert "s = 15" in result and "down" in result
    assert "Terminated" in result and "Truncated" in result
    assert "100" in result
    HTMLParser().feed(result)
