import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.agents.random_agent import make_random_policy
from src.lab.lab_1.src.visualization.step_rendering import (
    figure_to_pil,
    plot_step_keyframes,
    render_state_frame,
    save_episode_gif,
)
from src.lab.lab_1.src.visualization.step_trace import StepTrace, capture_episode_trace


@pytest.fixture(scope="module")
def cartpole_trace() -> StepTrace:
    return capture_episode_trace(
        "CartPole-v1",
        make_random_policy(2),
        EnvironmentConfig(),
        seed=3,
        max_steps=8,
    )


def test_capture_trace_shapes_and_consistency(cartpole_trace: StepTrace) -> None:
    trace = cartpole_trace
    assert trace.env_id == "CartPole-v1"
    assert trace.policy_label == "random"
    assert trace.truncated is True
    assert trace.episode_length == trace.actions.size == trace.rewards.size
    assert trace.observations.shape[0] == trace.episode_length + 1
    assert trace.observations.shape[1] == 4
    assert trace.cumulative_rewards[-1] == pytest.approx(trace.episode_return)
    assert trace.episode_return == pytest.approx(float(np.sum(trace.rewards)))


def test_capture_trace_is_reproducible() -> None:
    first = capture_episode_trace("CartPole-v1", make_random_policy(2), EnvironmentConfig(), seed=8, max_steps=5)
    second = capture_episode_trace("CartPole-v1", make_random_policy(2), EnvironmentConfig(), seed=8, max_steps=5)
    assert np.array_equal(first.actions, second.actions)
    assert np.array_equal(first.observations, second.observations)


def test_render_state_frame_returns_rgb_image(cartpole_trace: StepTrace) -> None:
    frame = render_state_frame(cartpole_trace, 1)
    assert frame.size[0] > 0 and frame.size[1] > 0
    assert frame.mode == "RGB"


def test_plot_step_keyframes_returns_figure(cartpole_trace: StepTrace) -> None:
    fig = plot_step_keyframes(cartpole_trace, num_frames=3)
    assert fig.axes
    plt.close(fig)


def test_figure_to_pil_closes_figure() -> None:
    fig = plt.figure(figsize=(1, 1))
    image = figure_to_pil(fig)
    assert image.mode == "RGB"
    assert not plt.fignums or fig.number not in plt.get_fignums()


def test_save_episode_gif_writes_file(tmp_path, cartpole_trace: StepTrace) -> None:
    target = tmp_path / "nested" / "trace.gif"
    returned = save_episode_gif(cartpole_trace, target, max_frames=3, fps=10)
    assert returned == target
    assert target.exists()
    assert target.stat().st_size > 0
