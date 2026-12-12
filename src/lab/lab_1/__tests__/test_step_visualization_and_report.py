from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.agents.random_agent import make_random_policy
from src.lab.lab_1.src.visualization.environment_step_plots import (
    capture_episode_trace,
    plot_cartpole_step_trajectory,
    plot_mountaincar_step_trajectory,
    plot_step_keyframes,
    save_episode_gif,
)
from src.lab.lab_1.src.visualization.html_report import generate_lab1_html_report


def test_step_trace_plots_and_gif(tmp_path: Path) -> None:
    env_cfg = EnvironmentConfig()
    cp_trace = capture_episode_trace("CartPole-v1", make_random_policy(2), env_cfg, seed=11, max_steps=15)
    mc_trace = capture_episode_trace("MountainCar-v0", make_random_policy(3), env_cfg, seed=11, max_steps=15)

    assert cp_trace.episode_length > 0
    assert cp_trace.observations.shape[0] == cp_trace.episode_length + 1
    assert mc_trace.episode_length == 15

    fig_cp = plot_cartpole_step_trajectory(cp_trace)
    fig_mc = plot_mountaincar_step_trajectory(mc_trace)
    fig_kf = plot_step_keyframes(cp_trace, num_frames=4)
    assert fig_cp is not None and fig_mc is not None and fig_kf is not None

    gif_path = save_episode_gif(cp_trace, tmp_path / "cp.gif", max_frames=8, fps=10)
    assert gif_path.exists() and gif_path.stat().st_size > 0


def test_generate_lab1_html_report_smoke(tmp_path: Path) -> None:
    artifacts = generate_lab1_html_report(
        output_dir=tmp_path,
        target_transitions=5_000,
        eval_episodes=5,
        baseline_episodes=10,
    )
    assert artifacts.html_path.exists()
    html_text = artifacts.html_path.read_text(encoding="utf-8")
    assert "CartPole-v1" in html_text
    assert "MountainCar-v0" in html_text
    assert "data:image/gif;base64," in html_text
    assert len(artifacts.asset_paths) == 23
    for asset in artifacts.asset_paths:
        assert asset.exists() and asset.stat().st_size > 0
