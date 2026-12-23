"""Step-level trajectory plots for CartPole and MountainCar episodes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .step_trace import StepTrace


def plot_cartpole_step_trajectory(
    random_trace: StepTrace,
    dp_trace: StepTrace | None = None,
) -> Figure:
    """Four-panel CartPole trajectory: position, pole angle, actions, return."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    traces = [random_trace] + ([dp_trace] if dp_trace is not None else [])
    colors = ["#dc2626", "#2563eb"]

    for trace, color in zip(traces, colors):
        t_obs = np.arange(trace.observations.shape[0])
        t_act = np.arange(trace.actions.shape[0])
        label = f"{trace.policy_label} (len={trace.episode_length}, ret={trace.episode_return:.0f})"
        axes[0, 0].plot(t_obs, trace.observations[:, 0], color=color, linewidth=2.0, label=label)
        axes[0, 1].plot(t_obs, np.degrees(trace.observations[:, 2]), color=color, linewidth=2.0, label=label)
        axes[1, 0].step(t_act, trace.actions, where="post", color=color, linewidth=1.6, alpha=0.88, label=trace.policy_label)
        axes[1, 1].plot(t_act + 1, trace.cumulative_rewards, color=color, linewidth=2.2, label=label)

    axes[0, 0].axhline(2.4, color="#64748b", linestyle="--", linewidth=1.2, label="Threshold ±2.4m")
    axes[0, 0].axhline(-2.4, color="#64748b", linestyle="--", linewidth=1.2)
    axes[0, 0].set_title("Cart Position x(t)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Step t")
    axes[0, 0].set_ylabel("Position (m)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=9)

    axes[0, 1].axhline(12.0, color="#64748b", linestyle="--", linewidth=1.2, label="Threshold ±12°")
    axes[0, 1].axhline(-12.0, color="#64748b", linestyle="--", linewidth=1.2)
    axes[0, 1].set_title("Pole Angle θ(t)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Step t")
    axes[0, 1].set_ylabel("Angle (deg)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=9)

    axes[1, 0].set_yticks([0, 1])
    axes[1, 0].set_yticklabels(["0 (Left)", "1 (Right)"])
    axes[1, 0].set_title("Action a(t) per Step", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Step t")
    axes[1, 0].set_ylabel("Action")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=9)

    axes[1, 1].set_title("Cumulative Reward per Step", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Step t")
    axes[1, 1].set_ylabel("Cumulative Reward")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=9)

    fig.suptitle("CartPole-v1 Step-by-Step Activity Trajectory", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], pad=2.0, w_pad=2.5, h_pad=2.5)
    return fig


def plot_mountaincar_step_trajectory(trace: StepTrace) -> Figure:
    """Four-panel MountainCar trajectory: position, velocity, actions, return."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    t_obs = np.arange(trace.observations.shape[0])
    t_act = np.arange(trace.actions.shape[0])

    axes[0, 0].plot(t_obs, trace.observations[:, 0], color="#059669", linewidth=2.0, label=trace.policy_label)
    axes[0, 0].axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.4, label="Goal (x = 0.5)")
    axes[0, 0].set_title("Car Position x(t)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Step t")
    axes[0, 0].set_ylabel("Position")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=9)

    axes[0, 1].plot(t_obs, trace.observations[:, 1], color="#7c3aed", linewidth=1.8)
    axes[0, 1].axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.2)
    axes[0, 1].set_title("Car Velocity v(t)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Step t")
    axes[0, 1].set_ylabel("Velocity")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].step(t_act, trace.actions, where="post", color="#ea580c", linewidth=1.5)
    axes[1, 0].set_yticks([0, 1, 2])
    axes[1, 0].set_yticklabels(["0 (Left)", "1 (Neutral)", "2 (Right)"])
    axes[1, 0].set_title("Action a(t) per Step", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Step t")
    axes[1, 0].set_ylabel("Action")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t_act + 1, trace.cumulative_rewards, color="#0f172a", linewidth=2.0)
    axes[1, 1].set_title("Cumulative Reward per Step (-1/step)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Step t")
    axes[1, 1].set_ylabel("Cumulative Reward")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(
        f"MountainCar-v0 Step-by-Step Activity ({trace.policy_label}, len={trace.episode_length}, ret={trace.episode_return:.0f})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96], pad=2.0, w_pad=2.5, h_pad=2.5)
    return fig


def plot_mountaincar_phase_portrait(trace: StepTrace) -> Figure:
    """Position-vs-velocity phase portrait colored by time step."""
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    pos = trace.observations[:, 0]
    vel = trace.observations[:, 1]
    steps = np.arange(pos.size)

    sc = ax.scatter(pos, vel, c=steps, cmap="plasma", s=26, zorder=4)
    ax.plot(pos, vel, color="#64748b", linewidth=1.0, alpha=0.55, zorder=3)
    ax.scatter([pos[0]], [vel[0]], color="#16a34a", s=95, marker="^", label="Start (t=0)", zorder=5)
    ax.scatter([pos[-1]], [vel[-1]], color="#dc2626", s=95, marker="X", label=f"End (t={steps[-1]})", zorder=5)
    ax.axvline(0.5, color="#dc2626", linestyle="--", linewidth=1.4, label="Goal (x = 0.5)")
    ax.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)

    fig.colorbar(sc, ax=ax, label="Time Step t")
    ax.set_title(f"MountainCar-v0 Phase Portrait: Position vs Velocity ({trace.policy_label})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Position x")
    ax.set_ylabel("Velocity v")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
