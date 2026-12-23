"""Learning diagnostics: DP maps, coverage, resources, model accuracy, fallbacks."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ...config.environment_config import EnvironmentConfig
from ..environments.factory import make_environment


def plot_dp_value_and_policy_map(
    vi_result,
    model,
    discretizer,
) -> Figure:
    """Project V*(s) and pi*(s) onto the (cart position, pole angle) plane."""
    bins = discretizer.spec.bins
    n0, n1, n2, n3 = bins
    known_state_mask = np.any(model.known_action_mask, axis=1)

    v_grid = vi_result.values[: discretizer.num_states].reshape(n0, n1, n2, n3)
    p_grid = vi_result.policy[: discretizer.num_states].reshape(n0, n1, n2, n3)
    k_grid = known_state_mask.reshape(n0, n1, n2, n3)

    v_sum = np.sum(np.where(k_grid, v_grid, 0.0), axis=(1, 3))
    k_cnt = np.sum(k_grid, axis=(1, 3))
    v_proj = np.where(k_cnt > 0, v_sum / np.maximum(k_cnt, 1), np.nan)

    p_map = np.full((n0, n2), -1.0, dtype=np.float64)
    for i0 in range(n0):
        for i2 in range(n2):
            sub_p = p_grid[i0, :, i2, :]
            valid = sub_p[sub_p >= 0]
            if valid.size > 0:
                p_map[i0, i2] = float(np.mean(valid))

    pos_edges = discretizer.spec.edges[0]
    ang_edges = np.degrees(discretizer.spec.edges[2])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))

    im0 = axes[0].imshow(
        v_proj.T,
        origin="lower",
        aspect="auto",
        extent=[float(pos_edges[0]), float(pos_edges[-1]), float(ang_edges[0]), float(ang_edges[-1])],
        cmap="viridis",
    )
    axes[0].set_title("Learned Value Function V*(s) Projection", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Cart Position (m)")
    axes[0].set_ylabel("Pole Angle (deg)")
    fig.colorbar(im0, ax=axes[0], label="Mean V*(s) on known states")

    masked_p = np.ma.masked_where(p_map.T < 0, p_map.T)
    cmap_p = plt.cm.coolwarm.with_extremes(bad="#e2e8f0")
    im1 = axes[1].imshow(
        masked_p,
        origin="lower",
        aspect="auto",
        extent=[float(pos_edges[0]), float(pos_edges[-1]), float(ang_edges[0]), float(ang_edges[-1])],
        cmap=cmap_p,
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title("Learned Policy π*(s) Action Tendency (0=Left, 1=Right)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Cart Position (m)")
    axes[1].set_ylabel("Pole Angle (deg)")
    fig.colorbar(im1, ax=axes[1], label="Mean Action (0=Left, 1=Right, Gray=Unknown)")

    fig.suptitle("CartPole-v1 — DP Value & Policy Spatial Map (Position × Angle)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], pad=2.0, w_pad=2.5)
    return fig


def plot_sampling_coverage_and_heatmap(
    samples,
    model,
    discretizer,
) -> Figure:
    """Coverage curves per checkpoint plus a log-scale visit-density map."""
    bins = discretizer.spec.bins
    n0, n1, n2, n3 = bins
    state_visits = np.sum(model.visit_counts, axis=1).reshape(n0, n1, n2, n3)
    visit_proj = np.sum(state_visits, axis=(1, 3)).astype(np.float64)

    pos_edges = discretizer.spec.edges[0]
    ang_edges = np.degrees(discretizer.spec.edges[2])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    checkpoints = samples.coverage.checkpoint_coverage
    if checkpoints:
        steps = [c[0] for c in checkpoints]
        u_states = [c[1] for c in checkpoints]
        u_pairs = [c[2] for c in checkpoints]
        u_edges = [c[3] for c in checkpoints]
        axes[0].plot(steps, u_states, "o-", linewidth=2.0, label="Unique States", color="#2563eb")
        axes[0].plot(steps, u_pairs, "s-", linewidth=2.0, label="Known (s, a) Pairs", color="#059669")
        axes[0].plot(steps, u_edges, "^-", linewidth=2.0, label="Successor Edges", color="#7c3aed")
        axes[0].legend()
    axes[0].set_title("State-Space Coverage Across Sample Checkpoints", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Collected Transitions")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, alpha=0.3)

    log_visits = np.log10(np.maximum(visit_proj.T, 1.0))
    log_visits = np.ma.masked_where(visit_proj.T == 0, log_visits)
    cmap_v = plt.cm.YlOrRd.with_extremes(bad="#f1f5f9")
    im = axes[1].imshow(
        log_visits,
        origin="lower",
        aspect="auto",
        extent=[float(pos_edges[0]), float(pos_edges[-1]), float(ang_edges[0]), float(ang_edges[-1])],
        cmap=cmap_v,
    )
    axes[1].set_title("Sample Visit Density log10(Visits) (Gray = Unvisited)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Cart Position (m)")
    axes[1].set_ylabel("Pole Angle (deg)")
    fig.colorbar(im, ax=axes[1], label="log10(Visits)")

    fig.suptitle("Empirical MDP Sampling Coverage & Visit Concentration", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], pad=2.0, w_pad=2.5)
    return fig


def plot_resource_comparison(vi_result, pi_result) -> Figure:
    """Wall/CPU time, peak memory and operation counts for VI vs PI."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    labels = ["Value Iteration", "Policy Iteration"]
    colors = ["#2563eb", "#059669"]

    vi_cpu = vi_result.cpu_time_seconds if vi_result.cpu_time_seconds is not None else vi_result.planning_time_seconds
    pi_cpu = pi_result.cpu_time_seconds if pi_result.cpu_time_seconds is not None else pi_result.planning_time_seconds
    x = np.arange(2)
    axes[0].bar(x - 0.16, [vi_result.planning_time_seconds, pi_result.planning_time_seconds], width=0.32, color="#3b82f6", label="Wall Time (s)")
    axes[0].bar(x + 0.16, [vi_cpu, pi_cpu], width=0.32, color="#f59e0b", label="CPU Time (s)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Seconds")
    axes[0].set_title("Wall Time vs CPU Time", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    vi_ram = (vi_result.peak_memory_bytes or 0) / 1024.0
    pi_ram = (pi_result.peak_memory_bytes or 0) / 1024.0
    axes[1].bar(labels, [vi_ram, pi_ram], color=colors, width=0.48)
    axes[1].set_ylabel("Peak Traced RAM (KiB)")
    axes[1].set_title("Peak Memory Footprint (CPU)", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x - 0.16, [vi_result.backup_count, pi_result.backup_count], width=0.32, color="#7c3aed", label="Backups")
    axes[2].bar(x + 0.16, [vi_result.edge_evaluation_count, pi_result.edge_evaluation_count], width=0.32, color="#0ea5e9", label="Edge Evals")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Operations Count")
    axes[2].set_title("Total Bellman Backups & Edge Evals", fontsize=11.5, fontweight="bold")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("VI vs PI — Computational Cost & Resource Profiling (GPU Time = N/A)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], pad=1.8, w_pad=2.2)
    return fig


def plot_discretization_tradeoff(
    env_cfg: EnvironmentConfig,
    bin_choices: tuple[int, ...] = (5, 10, 15),
    sample_budget: int = 10_000,
    eval_episodes: int = 15,
) -> Figure:
    """Compare unsupported-state share, planning time and return across bin counts."""
    from ...config.discretization_config import DiscretizationConfig
    from ...config.dynamic_programming_config import DPConfig
    from ..dynamic_programming.value_iteration import value_iteration
    from ..evaluation.policy_adapter import make_dp_policy
    from ..mdp.discretization import build_discretizer
    from ..mdp.empirical_model import estimate_empirical_mdp
    from ..mdp.sampling import collect_transitions

    unsupported_pcts: list[float] = []
    planning_times: list[float] = []
    mean_returns: list[float] = []

    for b in bin_choices:
        disc = build_discretizer(DiscretizationConfig(bins=(b, b, b, b)))
        dp_cfg = DPConfig(
            sampling_checkpoints=(sample_budget,),
            sampling_hard_cap=max(200_000, sample_budget),
            vi_max_sweeps=250,
            planning_wall_time_cap_seconds=5.0,
        )
        samples = collect_transitions(env_cfg, disc, dp_cfg)
        model = estimate_empirical_mdp(samples, disc)
        vi_res = value_iteration(model, dp_cfg)
        vi_policy = make_dp_policy(vi_res, model, disc, "vi_tradeoff", 2, "uniform_random")

        env = make_environment("CartPole-v1", env_cfg)
        rng = np.random.default_rng(1234 + b)
        rets: list[float] = []
        try:
            for ep in range(eval_episodes):
                obs, _ = env.reset(seed=6000 + ep)
                ep_r = 0.0
                while True:
                    act = int(vi_policy(np.asarray(obs, dtype=np.float64), rng))
                    obs, r, term, trunc, _ = env.step(act)
                    ep_r += float(r)
                    if term or trunc:
                        break
                rets.append(ep_r)
        finally:
            env.close()

        unsupported_pcts.append(samples.coverage.unsupported_state_percentage)
        planning_times.append(vi_res.planning_time_seconds)
        mean_returns.append(float(np.mean(rets)))

    labels = [f"{b} bins\n({b**4:,} st)" for b in bin_choices]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    axes[0].bar(labels, unsupported_pcts, color="#ef4444", width=0.5)
    axes[0].set_title("Unsupported States (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(labels, planning_times, color="#f59e0b", width=0.5)
    axes[1].set_title("VI Planning Time (s)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Seconds")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(labels, mean_returns, color="#2563eb", width=0.5)
    axes[2].set_title(f"Mean CartPole Return ({eval_episodes} eps)", fontsize=11.5, fontweight="bold")
    axes[2].set_ylabel("Mean Return")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Discretization Trade-off Across Bin Granularity ({sample_budget:,} samples)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], pad=1.8, w_pad=2.2)
    return fig


def plot_model_prediction_accuracy(
    samples,
    discretizer,
    env_cfg: EnvironmentConfig,
    heldout_budget: int = 3_000,
) -> Figure:
    """Measure held-out pair coverage and probability mass vs training size."""
    from dataclasses import replace as dc_replace
    from ...config.dynamic_programming_config import DPConfig
    from ..mdp.empirical_model import assess_model_predictions, estimate_empirical_mdp
    from ..mdp.sampling import collect_transitions

    heldout_cfg = DPConfig(
        sampling_checkpoints=(heldout_budget,),
        sampling_hard_cap=max(200_000, heldout_budget),
        sampling_seed_stream_name="validation",
    )
    heldout = collect_transitions(env_cfg, discretizer, heldout_cfg)

    total = len(samples.transitions)
    raw_budgets = sorted({min(total, b) for b in (2_000, 10_000, 50_000, total) if b <= total})
    if not raw_budgets:
        raw_budgets = [total]

    pair_rates: list[float] = []
    hit_rates: list[float] = []
    mean_probs: list[float] = []

    for b in raw_budgets:
        sub_samples = dc_replace(samples, transitions=samples.transitions[:b])
        sub_model = estimate_empirical_mdp(sub_samples, discretizer)
        pred = assess_model_predictions(sub_model, heldout)
        pair_rates.append(pred.covered_pair_rate * 100.0)
        hit_rates.append(pred.successor_support_rate * 100.0)
        mean_probs.append(pred.mean_assigned_probability * 100.0)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))
    axes[0].plot(raw_budgets, pair_rates, "o-", linewidth=2.2, color="#2563eb", label="Held-out Pair Coverage (%)")
    axes[0].plot(raw_budgets, hit_rates, "s-", linewidth=2.2, color="#059669", label="Successor Support Hit Rate (%)")
    axes[0].set_title("Model Predictive Coverage on Held-Out Transitions", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Training Transitions")
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(raw_budgets, mean_probs, "^-", linewidth=2.2, color="#7c3aed")
    axes[1].set_title("Mean Probability Assigned to True Next State", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Training Transitions")
    axes[1].set_ylabel("Mean Assigned Probability (%)")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Empirical Transition Model Validation vs Sample Budget", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93], pad=2.0, w_pad=2.5)
    return fig


def plot_fallback_locations(
    vi_result,
    model,
    discretizer,
    env_cfg: EnvironmentConfig,
    episodes: int = 25,
) -> Figure:
    """Scatter known-policy states vs states where the adapter fell back."""
    from ..evaluation.policy_adapter import make_dp_policy

    vi_policy = make_dp_policy(vi_result, model, discretizer, "vi_fb_map", 2, "uniform_random")
    env = make_environment("CartPole-v1", env_cfg)
    rng = np.random.default_rng(777)

    known_pos: list[float] = []
    known_ang: list[float] = []
    fb_pos: list[float] = []
    fb_ang: list[float] = []

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=8000 + ep)
            while True:
                obs_arr = np.asarray(obs, dtype=np.float64)
                prev_fb = vi_policy.fallback_steps
                act = int(vi_policy(obs_arr, rng))
                is_fb = vi_policy.fallback_steps > prev_fb
                pos_val = float(obs_arr[0])
                ang_deg = math.degrees(float(obs_arr[2]))
                if is_fb:
                    fb_pos.append(pos_val)
                    fb_ang.append(ang_deg)
                else:
                    known_pos.append(pos_val)
                    known_ang.append(ang_deg)
                obs, _, term, trunc, _ = env.step(act)
                if term or trunc:
                    break
    finally:
        env.close()

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    if known_pos:
        ax.scatter(known_pos, known_ang, s=14, alpha=0.35, color="#2563eb", label=f"Known DP Action ({len(known_pos):,} steps)")
    if fb_pos:
        ax.scatter(fb_pos, fb_ang, s=42, marker="x", color="#dc2626", linewidths=1.5, label=f"Fallback -> Random ({len(fb_pos):,} steps)")
    ax.axvline(-2.4, color="#64748b", linestyle="--", linewidth=1.1)
    ax.axvline(2.4, color="#64748b", linestyle="--", linewidth=1.1)
    ax.axhline(-12.0, color="#64748b", linestyle="--", linewidth=1.1)
    ax.axhline(12.0, color="#64748b", linestyle="--", linewidth=1.1)
    ax.set_title(f"VI Policy Rollout — Known States vs Fallback Locations ({episodes} episodes)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Cart Position (m)")
    ax.set_ylabel("Pole Angle (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_return_histogram(comparison_res) -> Figure:
    """Overlaid return histograms for the three evaluated policies."""
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    palette = ["#dc2626", "#2563eb", "#059669"]

    for eval_res, color in zip(comparison_res.evaluations, palette):
        returns = np.asarray([ep.episode_return for ep in eval_res.episodes], dtype=np.float64)
        ax.hist(
            returns,
            bins=15,
            alpha=0.45,
            color=color,
            edgecolor=color,
            linewidth=1.2,
            label=f"{eval_res.policy_id} (mean={eval_res.summary.mean_return:.1f})",
        )
        ax.axvline(eval_res.summary.mean_return, color=color, linestyle="--", linewidth=2.0)

    ax.set_title("CartPole-v1 Episode Return Distribution (Histogram)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Episode Return")
    ax.set_ylabel("Episode Count")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
