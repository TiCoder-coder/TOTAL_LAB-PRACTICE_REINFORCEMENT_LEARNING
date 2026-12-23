"""Rendering individual episode steps into images, keyframes and GIFs."""

from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from .step_trace import StepTrace


def figure_to_pil(fig: Figure) -> Image.Image:
    """Rasterize a figure to an RGB PIL image and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_state_frame(
    trace: StepTrace,
    step_idx: int,
) -> Image.Image:
    """Draw the environment state at ``step_idx`` as a PIL image.

    CartPole is drawn as a cart and pole, MountainCar as a car on the hill
    profile. The action taken and cumulative reward are annotated.
    """
    obs = trace.observations[step_idx]
    act = int(trace.actions[step_idx]) if step_idx < trace.actions.size else None
    cum_r = float(trace.cumulative_rewards[step_idx - 1]) if step_idx > 0 else 0.0

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    if "CartPole" in trace.env_id:
        x = float(obs[0])
        theta = float(obs[2])
        ax.set_xlim(-2.8, 2.8)
        ax.set_ylim(-0.3, 1.55)
        ax.axhline(0.0, color="#334155", linewidth=2.0)
        ax.axvline(-2.4, color="#ef4444", linestyle="--", linewidth=1.0)
        ax.axvline(2.4, color="#ef4444", linestyle="--", linewidth=1.0)

        cart = patches.Rectangle((x - 0.35, 0.02), 0.7, 0.22, facecolor="#1d4ed8", edgecolor="#0f172a")
        ax.add_patch(cart)
        pole_len = 0.95
        px = x + pole_len * math.sin(theta)
        py = 0.24 + pole_len * math.cos(theta)
        ax.plot([x, px], [0.24, py], color="#b45309", linewidth=5.0, solid_capstyle="round")
        ax.scatter([x], [0.24], color="#f59e0b", s=45, zorder=5)

        if act is not None:
            dx = -0.35 if act == 0 else 0.35
            ax.arrow(x, 0.13, dx, 0.0, head_width=0.07, head_length=0.1, color="#16a34a", zorder=6)

        act_txt = ("Left(0)" if act == 0 else "Right(1)") if act is not None else "End"
        ax.set_title(f"{trace.policy_label} | t={step_idx} | act={act_txt}", fontsize=9.5)
        ax.text(
            -2.65,
            1.35,
            f"x={x:+.2f}m  theta={math.degrees(theta):+.1f}°  R={cum_r:.0f}",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )
        ax.set_yticks([])
    else:
        pos = float(obs[0])
        vel = float(obs[1])
        xs = np.linspace(-1.2, 0.6, 200)
        ys = np.sin(3.0 * xs) * 0.45 + 0.55
        ax.plot(xs, ys, color="#334155", linewidth=2.2)
        ax.fill_between(xs, 0.0, ys, color="#e2e8f0", alpha=0.6)

        goal_y = math.sin(3.0 * 0.5) * 0.45 + 0.55
        ax.plot([0.5, 0.5], [goal_y, goal_y + 0.22], color="#0f172a", linewidth=1.8)
        flag = patches.Polygon([[0.5, goal_y + 0.22], [0.62, goal_y + 0.17], [0.5, goal_y + 0.12]], color="#dc2626")
        ax.add_patch(flag)

        car_y = math.sin(3.0 * pos) * 0.45 + 0.55
        slope = 3.0 * 0.45 * math.cos(3.0 * pos)
        angle = math.atan(slope)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        def _rot(lx: float, ly: float) -> tuple[float, float]:
            return (pos + lx * cos_a - ly * sin_a, car_y + lx * sin_a + ly * cos_a)

        body_pts = [_rot(-0.085, 0.025), _rot(0.085, 0.025), _rot(0.075, 0.075), _rot(-0.075, 0.075)]
        cabin_pts = [_rot(-0.05, 0.075), _rot(0.045, 0.075), _rot(0.025, 0.118), _rot(-0.035, 0.118)]
        ax.add_patch(patches.Polygon(body_pts, closed=True, facecolor="#2563eb", edgecolor="#0f172a", linewidth=1.2, zorder=5))
        ax.add_patch(patches.Polygon(cabin_pts, closed=True, facecolor="#93c5fd", edgecolor="#0f172a", linewidth=1.0, zorder=5))

        for wx in (-0.05, 0.05):
            w_cx, w_cy = _rot(wx, 0.022)
            ax.add_patch(patches.Circle((w_cx, w_cy), 0.022, facecolor="#1e293b", edgecolor="#0f172a", zorder=6))
            ax.add_patch(patches.Circle((w_cx, w_cy), 0.009, facecolor="#e2e8f0", zorder=7))

        if act is not None and act != 1:
            dx = -0.16 if act == 0 else 0.16
            ax.arrow(pos, car_y + 0.145, dx, 0.0, head_width=0.04, head_length=0.05, color="#16a34a", zorder=8)

        ax.set_xlim(-1.25, 0.68)
        ax.set_ylim(0.0, 1.32)
        act_txt = {0: "Left(0)", 1: "None(1)", 2: "Right(2)", None: "End"}[act]
        ax.set_title(f"{trace.policy_label} | t={step_idx} | act={act_txt}", fontsize=9.5)
        ax.text(
            -1.2,
            1.14,
            f"pos={pos:+.2f}  vel={vel:+.3f}  R={cum_r:.0f}",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )
        ax.set_yticks([])

    fig.tight_layout()
    return figure_to_pil(fig)


def plot_step_keyframes(trace: StepTrace, num_frames: int = 6) -> Figure:
    """Grid of evenly spaced rendered frames across the episode."""
    total_steps = trace.observations.shape[0]
    if total_steps <= num_frames:
        indices = list(range(total_steps))
    else:
        indices = np.unique(np.linspace(0, total_steps - 1, num_frames, dtype=int)).tolist()

    cols = 3 if len(indices) > 3 else len(indices)
    rows = math.ceil(len(indices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, step_idx in zip(axes_flat, indices):
        frame = render_state_frame(trace, step_idx)
        ax.imshow(frame)
        ax.axis("off")

    for ax in axes_flat[len(indices) :]:
        ax.axis("off")

    fig.suptitle(f"{trace.env_id} — Keyframes ({trace.policy_label})", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95], pad=1.4, w_pad=1.5, h_pad=1.5)
    return fig


def save_episode_gif(
    trace: StepTrace,
    output_path: Path,
    max_frames: int = 100,
    fps: int = 15,
) -> Path:
    """Render at most ``max_frames`` frames into an animated GIF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = trace.observations.shape[0]
    if total <= max_frames:
        indices = list(range(total))
    else:
        indices = np.unique(np.linspace(0, total - 1, max_frames, dtype=int)).tolist()

    frames = [render_state_frame(trace, idx) for idx in indices]
    duration_ms = max(20, int(1000 / fps))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return output_path
