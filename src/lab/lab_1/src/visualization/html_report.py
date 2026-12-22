import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
import io
import json
from pathlib import Path
import re

import markdown
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ...config.baseline_config import BaselineConfig
from ...config.discretization_config import DiscretizationConfig
from ...config.dynamic_programming_config import DPConfig
from ...config.environment_config import EnvironmentConfig
from ...config.evaluation_config import EvaluationConfig
from ..agents.random_agent import make_random_policy
from ..dynamic_programming.policy_iteration import policy_iteration
from ..dynamic_programming.value_iteration import value_iteration
from ..environments.inspection import collect_environment_infos
from ..evaluation.evaluate_rollouts import compare_policies
from ..evaluation.metrics import compare_planning_results
from ..evaluation.policy_adapter import make_dp_policy
from ..experiments.random_baseline import run_random_baseline
from ..mdp.discretization import build_discretizer, describe_discretization
from ..mdp.empirical_model import estimate_empirical_mdp, validate_empirical_mdp
from ..mdp.sampling import collect_transitions
from .baseline_plots import plot_random_baseline
from .comparison_plots import plot_mean_return_comparison, plot_return_distribution, plot_return_traces
from .discretization_plots import plot_discretization
from .dp_plots import plot_planning_convergence
from .environment_step_plots import (
    capture_episode_trace,
    plot_cartpole_step_trajectory,
    plot_discretization_tradeoff,
    plot_dp_value_and_policy_map,
    plot_fallback_locations,
    plot_model_prediction_accuracy,
    plot_mountaincar_phase_portrait,
    plot_mountaincar_step_trajectory,
    plot_resource_comparison,
    plot_return_histogram,
    plot_sampling_coverage_and_heatmap,
    plot_step_keyframes,
    save_episode_gif,
)


@dataclass(frozen=True)
class Lab1ReportArtifacts:
    html_path: Path
    asset_paths: tuple[Path, ...]


def _save_figure(fig: Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=150, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_file_base64(path: Path, mime: str) -> str:
    raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def generate_lab1_html_report(
    output_dir: Path,
    target_transitions: int = 50_000,
    eval_episodes: int = 50,
    baseline_episodes: int = 100,
) -> Lab1ReportArtifacts:
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved_assets: list[Path] = []

    env_cfg = EnvironmentConfig()
    env_infos = collect_environment_infos(env_cfg)

    base_cfg = BaselineConfig(episodes_per_environment=baseline_episodes)
    baseline_res = run_random_baseline(env_cfg, base_cfg)

    disc_cfg = DiscretizationConfig()
    discretizer = build_discretizer(disc_cfg)
    disc_report = describe_discretization(discretizer)

    checkpoints = (target_transitions,) if target_transitions <= 10_000 else (10_000, target_transitions)
    dp_cfg = DPConfig(sampling_checkpoints=checkpoints, sampling_hard_cap=max(200_000, target_transitions))
    samples = collect_transitions(env_cfg, discretizer, dp_cfg)
    model = estimate_empirical_mdp(samples, discretizer)
    validation = validate_empirical_mdp(model)

    vi_result = value_iteration(model, dp_cfg)
    pi_result = policy_iteration(model, dp_cfg)
    planning_cmp = compare_planning_results(vi_result, pi_result)

    eval_cfg = EvaluationConfig(episodes_per_policy=eval_episodes, rolling_window=min(10, eval_episodes))
    comparison_res = compare_policies(model, vi_result, pi_result, discretizer, env_cfg, dp_cfg, eval_cfg)

    cp_random_policy = make_random_policy(2)
    cp_vi_policy = make_dp_policy(
        vi_result,
        model,
        discretizer,
        "value_iteration",
        2,
        eval_cfg.fallback_strategy,
    )
    mc_random_policy = make_random_policy(3)

    cp_rand_trace = capture_episode_trace("CartPole-v1", cp_random_policy, env_cfg, seed=700, policy_label="Random Agent")
    cp_vi_trace = capture_episode_trace("CartPole-v1", cp_vi_policy, env_cfg, seed=700, policy_label="VI Policy")
    mc_rand_trace = capture_episode_trace("MountainCar-v0", mc_random_policy, env_cfg, seed=700, policy_label="Random Agent")

    cp_traj_path = assets_dir / "cartpole_step_trajectory.png"
    cp_traj_uri = _save_figure(plot_cartpole_step_trajectory(cp_rand_trace, cp_vi_trace), cp_traj_path)
    saved_assets.append(cp_traj_path)

    cp_rand_kf_path = assets_dir / "cartpole_random_keyframes.png"
    cp_rand_kf_uri = _save_figure(plot_step_keyframes(cp_rand_trace), cp_rand_kf_path)
    saved_assets.append(cp_rand_kf_path)

    cp_dp_kf_path = assets_dir / "cartpole_dp_keyframes.png"
    cp_dp_kf_uri = _save_figure(plot_step_keyframes(cp_vi_trace), cp_dp_kf_path)
    saved_assets.append(cp_dp_kf_path)

    mc_traj_path = assets_dir / "mountaincar_step_trajectory.png"
    mc_traj_uri = _save_figure(plot_mountaincar_step_trajectory(mc_rand_trace), mc_traj_path)
    saved_assets.append(mc_traj_path)

    mc_kf_path = assets_dir / "mountaincar_random_keyframes.png"
    mc_kf_uri = _save_figure(plot_step_keyframes(mc_rand_trace), mc_kf_path)
    saved_assets.append(mc_kf_path)

    mc_phase_path = assets_dir / "mountaincar_phase_portrait.png"
    mc_phase_uri = _save_figure(plot_mountaincar_phase_portrait(mc_rand_trace), mc_phase_path)
    saved_assets.append(mc_phase_path)

    cp_rand_gif = save_episode_gif(cp_rand_trace, assets_dir / "cartpole_random.gif", max_frames=80, fps=12)
    cp_vi_gif = save_episode_gif(cp_vi_trace, assets_dir / "cartpole_vi.gif", max_frames=90, fps=15)
    mc_rand_gif = save_episode_gif(mc_rand_trace, assets_dir / "mountaincar_random.gif", max_frames=80, fps=15)
    saved_assets.extend([cp_rand_gif, cp_vi_gif, mc_rand_gif])

    cp_rand_gif_uri = _encode_file_base64(cp_rand_gif, "image/gif")
    cp_vi_gif_uri = _encode_file_base64(cp_vi_gif, "image/gif")
    mc_rand_gif_uri = _encode_file_base64(mc_rand_gif, "image/gif")

    base_cp_path = assets_dir / "baseline_cartpole.png"
    base_cp_uri = _save_figure(plot_random_baseline(baseline_res, "CartPole-v1"), base_cp_path)
    base_mc_path = assets_dir / "baseline_mountaincar.png"
    base_mc_uri = _save_figure(plot_random_baseline(baseline_res, "MountainCar-v0"), base_mc_path)
    disc_path = assets_dir / "discretization.png"
    disc_uri = _save_figure(plot_discretization(disc_report), disc_path)
    tradeoff_bins = (5, 10, 15) if target_transitions >= 50_000 else (4, 6, 8)
    tradeoff_path = assets_dir / "discretization_tradeoff.png"
    tradeoff_uri = _save_figure(
        plot_discretization_tradeoff(
            env_cfg,
            bin_choices=tradeoff_bins,
            sample_budget=min(10_000, target_transitions),
            eval_episodes=min(15, eval_episodes),
        ),
        tradeoff_path,
    )
    cov_path = assets_dir / "sampling_coverage_heatmap.png"
    cov_uri = _save_figure(plot_sampling_coverage_and_heatmap(samples, model, discretizer), cov_path)
    pred_acc_path = assets_dir / "model_prediction_accuracy.png"
    pred_acc_uri = _save_figure(
        plot_model_prediction_accuracy(
            samples,
            discretizer,
            env_cfg,
            heldout_budget=min(1_000, target_transitions),
        ),
        pred_acc_path,
    )
    dp_map_path = assets_dir / "dp_value_policy_map.png"
    dp_map_uri = _save_figure(plot_dp_value_and_policy_map(vi_result, model, discretizer), dp_map_path)
    dp_conv_path = assets_dir / "dp_convergence.png"
    dp_conv_uri = _save_figure(plot_planning_convergence(planning_cmp), dp_conv_path)
    res_cmp_path = assets_dir / "dp_resource_comparison.png"
    res_cmp_uri = _save_figure(plot_resource_comparison(vi_result, pi_result), res_cmp_path)
    fb_loc_path = assets_dir / "dp_fallback_locations.png"
    fb_loc_uri = _save_figure(
        plot_fallback_locations(vi_result, model, discretizer, env_cfg, episodes=min(30, eval_episodes)),
        fb_loc_path,
    )
    cmp_mean_path = assets_dir / "comparison_mean_return.png"
    cmp_mean_uri = _save_figure(plot_mean_return_comparison(comparison_res), cmp_mean_path)
    cmp_dist_path = assets_dir / "comparison_distribution.png"
    cmp_dist_uri = _save_figure(plot_return_distribution(comparison_res), cmp_dist_path)
    cmp_hist_path = assets_dir / "comparison_return_histogram.png"
    cmp_hist_uri = _save_figure(plot_return_histogram(comparison_res), cmp_hist_path)
    cmp_traces_path = assets_dir / "comparison_return_traces.png"
    cmp_traces_uri = _save_figure(plot_return_traces(comparison_res), cmp_traces_path)
    saved_assets.extend([
        base_cp_path,
        base_mc_path,
        disc_path,
        tradeoff_path,
        cov_path,
        pred_acc_path,
        dp_map_path,
        dp_conv_path,
        res_cmp_path,
        fb_loc_path,
        cmp_mean_path,
        cmp_dist_path,
        cmp_hist_path,
        cmp_traces_path,
    ])

    env_rows = "".join(
        f"<tr class='row-alt-{idx % 2}'>"
        f"<td><span class='badge badge-env'>{escape(info.env_id)}</span></td>"
        f"<td>{info.observation_shape[0]}D liên tục</td>"
        f"<td><span class='badge badge-act'>Discrete({info.action_count})</span></td>"
        f"<td>{escape(info.reward_rule)}</td>"
        f"<td>{escape(info.termination_rule)}</td>"
        f"<td><span class='badge badge-step'>{info.max_episode_steps} steps</span></td></tr>"
        for idx, info in enumerate(env_infos)
    )

    eval_by_id = {res.policy_id: res for res in comparison_res.evaluations}
    best_mean = max(res.summary.mean_return for res in comparison_res.evaluations)
    eval_rows_list = []
    for res in comparison_res.evaluations:
        pid = res.policy_id.lower()
        badge_cls = "badge-rand" if "rand" in pid else ("badge-vi" if "value" in pid or pid == "vi" else "badge-pi")
        is_best = abs(res.summary.mean_return - best_mean) < 1e-9
        row_cls = "row-best" if is_best else ""
        fb_str = "N/A" if res.fallback_frequency is None else f"{res.fallback_frequency:.2%}"
        eval_rows_list.append(
            f"<tr class='{row_cls}'>"
            f"<td><span class='badge {badge_cls}'>{escape(res.policy_id)}</span></td>"
            f"<td>{res.summary.episode_count}</td>"
            f"<td><strong>{res.summary.mean_return:.2f}</strong> ± {res.summary.std_return:.2f}</td>"
            f"<td>{res.summary.median_return:.1f}</td>"
            f"<td>{res.summary.min_return:.0f} / {res.summary.max_return:.0f}</td>"
            f"<td>{fb_str}</td></tr>"
        )
    eval_rows = "".join(eval_rows_list)

    planning_rows = "".join(
        f"<tr class='row-alt-{idx % 2}'>"
        f"<td><strong>{escape(metric)}</strong></td>"
        f"<td class='col-vi'>{escape(vi_val)}</td>"
        f"<td class='col-pi'>{escape(pi_val)}</td></tr>"
        for idx, (metric, vi_val, pi_val) in enumerate(planning_cmp.metrics_table)
    )

    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    known_states_count = samples.coverage.unique_ordinary_states
    model_bytes = (
        model.row_offsets.nbytes
        + model.successor_indices.nbytes
        + model.probabilities.nbytes
        + model.transition_counts.nbytes
        + model.visit_counts.nbytes
        + model.expected_rewards.nbytes
        + model.known_action_mask.nbytes
    )
    vi_eval = eval_by_id["value_iteration"].summary.mean_return if "value_iteration" in eval_by_id else next(
        (r.summary.mean_return for r in comparison_res.evaluations if "vi" in r.policy_id.lower() or "value" in r.policy_id.lower()),
        0.0,
    )
    pi_eval = eval_by_id["policy_iteration"].summary.mean_return if "policy_iteration" in eval_by_id else next(
        (r.summary.mean_return for r in comparison_res.evaluations if "pi" in r.policy_id.lower() or "policy" in r.policy_id.lower()),
        0.0,
    )
    rand_eval = eval_by_id["random"].summary.mean_return if "random" in eval_by_id else next(
        (r.summary.mean_return for r in comparison_res.evaluations if "rand" in r.policy_id.lower()),
        0.0,
    )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Lab 1 — Reinforcement Learning Executive Report</title>
<style>
  :root {{
    --bg-primary: #0b0f19;
    --bg-secondary: #111827;
    --bg-card: #1e293b;
    --border-color: #334155;
    --border-highlight: #475569;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --accent-primary: #38bdf8;
    --accent-glow: rgba(56, 189, 248, 0.15);
    --success: #10b981;
    --success-glow: rgba(16, 185, 129, 0.16);
    --warning: #f59e0b;
    --warning-glow: rgba(245, 158, 11, 0.16);
    --danger: #ef4444;
    --danger-glow: rgba(239, 68, 68, 0.16);
    --purple: #a855f7;
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 16px;
    --radius-xl: 22px;
    --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.35);
    --shadow-lg: 0 10px 25px rgba(0, 0, 0, 0.45);
  }}
  .light-mode {{
    --bg-primary: #f1f5f9;
    --bg-secondary: #ffffff;
    --bg-card: #ffffff;
    --border-color: #cbd5e1;
    --border-highlight: #94a3b8;
    --text-primary: #0f172a;
    --text-secondary: #334155;
    --text-muted: #64748b;
    --accent-primary: #0284c7;
    --accent-glow: rgba(2, 132, 199, 0.12);
    --success: #059669;
    --success-glow: rgba(5, 150, 105, 0.12);
    --warning: #d97706;
    --warning-glow: rgba(217, 119, 6, 0.12);
    --danger: #dc2626;
    --danger-glow: rgba(220, 38, 38, 0.12);
    --purple: #7c3aed;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg-primary); color: var(--text-primary); line-height: 1.65; font-size: 15px; transition: background-color 0.25s, color 0.25s; }}
  header.top-header {{ position: sticky; top: 0; z-index: 100; background: rgba(17, 24, 39, 0.92); backdrop-filter: blur(12px); border-bottom: 1px solid var(--border-color); }}
  .light-mode header.top-header {{ background: rgba(255, 255, 255, 0.94); }}
  .header-container {{ max-width: 1280px; margin: 0 auto; padding: 12px 24px; display: flex; align-items: center; justify-content: space-between; gap: 14px; }}
  .header-brand {{ display: flex; align-items: center; gap: 10px; flex-shrink: 0; }}
  .brand-badge {{ width: 36px; height: 36px; border-radius: var(--radius-sm); background: linear-gradient(135deg, #0284c7, #38bdf8); display: flex; align-items: center; justify-content: center; color: #fff; font-weight: 800; font-size: 14px; }}
  .brand-title {{ font-size: 14px; font-weight: 700; color: var(--text-primary); }}
  .brand-subtitle {{ font-size: 10.5px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .top-nav {{ display: flex; align-items: center; gap: 4px; overflow-x: auto; scrollbar-width: none; }}
  .top-nav::-webkit-scrollbar {{ display: none; }}
  .nav-pill {{ padding: 6px 11px; color: var(--text-secondary); text-decoration: none; font-size: 12px; font-weight: 600; border-radius: 999px; white-space: nowrap; transition: 0.2s; }}
  .nav-pill:hover, .nav-pill.active {{ background: var(--bg-card); color: var(--accent-primary); }}
  .theme-toggle-btn {{ background: var(--bg-card); border: 1px solid var(--border-color); color: var(--text-primary); padding: 6px 12px; border-radius: var(--radius-sm); cursor: pointer; font-size: 12px; font-weight: 600; flex-shrink: 0; }}
  main.main-content {{ max-width: 1280px; margin: 0 auto; padding: 30px 24px 80px; }}
  .hero-banner {{ background: linear-gradient(135deg, rgba(30, 41, 59, 0.96), rgba(15, 23, 42, 0.98)); border: 1px solid var(--border-highlight); border-radius: var(--radius-xl); padding: 34px; margin-bottom: 32px; box-shadow: var(--shadow-lg); }}
  .light-mode .hero-banner {{ background: linear-gradient(135deg, #ffffff, #eff6ff); border-color: #cbd5e1; box-shadow: 0 4px 18px rgba(15, 23, 42, 0.08); }}
  .hero-title {{ font-size: 27px; font-weight: 800; margin-bottom: 8px; color: var(--text-primary); }}
  .hero-description {{ font-size: 14px; color: var(--text-secondary); margin-bottom: 18px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 16px; margin-top: 18px; }}
  .kpi-card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-top: 4px solid var(--accent-primary); border-radius: var(--radius-md); padding: 18px; }}
  .kpi-card.kpi-rand {{ border-top-color: var(--danger); }}
  .kpi-card.kpi-vi {{ border-top-color: var(--accent-primary); }}
  .kpi-card.kpi-pi {{ border-top-color: var(--success); }}
  .kpi-card.kpi-mdp {{ border-top-color: var(--purple); }}
  .kpi-label {{ font-size: 11.5px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 26px; font-weight: 800; color: var(--text-primary); }}
  .section-container {{ margin-bottom: 42px; scroll-margin-top: 74px; }}
  .section-header {{ display: flex; align-items: center; gap: 12px; margin-bottom: 18px; padding-bottom: 10px; border-bottom: 1px solid var(--border-color); }}
  .section-number {{ width: 32px; height: 32px; background: var(--accent-glow); border: 1px solid var(--accent-primary); border-radius: var(--radius-sm); display: inline-flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; color: var(--accent-primary); }}
  .section-title {{ font-size: 21px; font-weight: 800; color: var(--text-primary); }}
  .card {{ background: var(--bg-secondary); border: 1px solid var(--border-color); border-radius: var(--radius-lg); padding: 24px; margin-bottom: 20px; box-shadow: var(--shadow-md); }}
  .table-responsive {{ overflow-x: auto; margin: 14px 0; border-radius: var(--radius-md); border: 1px solid var(--border-color); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; text-align: left; }}
  th {{ background: linear-gradient(90deg, #1e293b, #334155); color: #ffffff; font-weight: 700; padding: 11px 14px; white-space: nowrap; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid var(--border-color); color: var(--text-secondary); }}
  tr.row-alt-1 td {{ background: rgba(148, 163, 184, 0.06); }}
  tr.row-best td {{ background: var(--success-glow) !important; color: var(--text-primary); }}
  td.col-vi {{ background: var(--accent-glow); color: var(--accent-primary); font-weight: 700; }}
  td.col-pi {{ background: var(--success-glow); color: var(--success); font-weight: 700; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap; }}
  .badge-env {{ background: var(--accent-glow); color: var(--accent-primary); border: 1px solid rgba(56, 189, 248, 0.35); }}
  .badge-act {{ background: rgba(168, 85, 247, 0.16); color: var(--purple); border: 1px solid rgba(168, 85, 247, 0.35); }}
  .badge-step {{ background: var(--warning-glow); color: var(--warning); border: 1px solid rgba(245, 158, 11, 0.35); }}
  .badge-rand {{ background: var(--danger-glow); color: var(--danger); border: 1px solid rgba(239, 68, 68, 0.35); }}
  .badge-vi {{ background: var(--accent-glow); color: var(--accent-primary); border: 1px solid rgba(56, 189, 248, 0.35); }}
  .badge-pi {{ background: var(--success-glow); color: var(--success); border: 1px solid rgba(16, 185, 129, 0.35); }}
  .gif-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 18px; margin: 14px 0 22px; }}
  .gif-card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 14px; text-align: center; }}
  .gif-card img {{ width: 100%; border-radius: var(--radius-sm); cursor: pointer; background: #fff; }}
  .caption {{ font-size: 13px; font-weight: 600; color: var(--text-primary); margin-top: 8px; }}
  .image-container {{ margin: 18px 0; background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 14px; text-align: center; }}
  .report-img {{ width: 100%; max-width: 1180px; border-radius: var(--radius-sm); cursor: pointer; background: #ffffff; }}
  .callout {{ border-left: 4px solid var(--accent-primary); background: var(--accent-glow); padding: 11px 15px; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; margin-top: 10px; text-align: left; font-size: 13.5px; color: var(--text-primary); }}
  .diff-box {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin: 14px 0; }}
  .diff-column {{ background: var(--bg-card); border-radius: var(--radius-sm); padding: 14px; border-left: 4px solid var(--border-color); }}
  .diff-column.danger {{ border-left-color: var(--danger); background: var(--danger-glow); }}
  .diff-column.success {{ border-left-color: var(--success); background: var(--success-glow); }}
  .diff-label {{ font-size: 12px; font-weight: 800; text-transform: uppercase; margin-bottom: 4px; }}
  .modal {{ display: none; position: fixed; z-index: 1000; left: 0; top: 0; width: 100%; height: 100%; background: rgba(0, 0, 0, 0.88); backdrop-filter: blur(6px); justify-content: center; align-items: center; flex-direction: column; }}
  .modal-content {{ max-width: 94vw; max-height: 88vh; border-radius: var(--radius-md); background: #fff; }}
  .modal-caption {{ color: #f8fafc; margin-top: 12px; font-size: 14px; }}
  .modal-close {{ position: absolute; top: 20px; right: 32px; color: #f8fafc; font-size: 36px; cursor: pointer; font-weight: bold; }}
</style>
</head>
<body class="light-mode">
<header class="top-header">
  <div class="header-container">
    <div class="header-brand">
      <div class="brand-badge">RL</div>
      <div>
        <div class="brand-title">Lab 1 Executive Report</div>
        <div class="brand-subtitle">CartPole-v1 &amp; MountainCar-v0</div>
      </div>
    </div>
    <nav class="top-nav">
      <a class="nav-pill active" href="#sec-overview">Overview</a>
      <a class="nav-pill" href="#sec-envs">1. Envs</a>
      <a class="nav-pill" href="#sec-steps">2. Step-by-Step</a>
      <a class="nav-pill" href="#sec-baseline">3. Baseline</a>
      <a class="nav-pill" href="#sec-dp">4. Discretization &amp; DP</a>
      <a class="nav-pill" href="#sec-eval">5. Evaluation</a>
    </nav>
    <button class="theme-toggle-btn" id="themeBtn" onclick="toggleTheme()">🌙 Dark Mode</button>
  </div>
</header>

<main class="main-content">
  <section class="hero-banner" id="sec-overview">
    <h1 class="hero-title">LAB 1 — NỀN TẢNG REINFORCEMENT LEARNING</h1>
    <p class="hero-description">Generated: {escape(now_str)} · Samples: {samples.coverage.total_transitions:,} transitions · Grid: {discretizer.num_states:,} states · Eval: {eval_episodes} episodes/policy</p>
    <div class="kpi-grid">
      <div class="kpi-card kpi-rand"><div class="kpi-label">Random Agent (CartPole)</div><div class="kpi-value">{rand_eval:.2f}</div></div>
      <div class="kpi-card kpi-vi"><div class="kpi-label">Value Iteration (CartPole)</div><div class="kpi-value">{vi_eval:.2f}</div></div>
      <div class="kpi-card kpi-pi"><div class="kpi-label">Policy Iteration (CartPole)</div><div class="kpi-value">{pi_eval:.2f}</div></div>
      <div class="kpi-card kpi-mdp"><div class="kpi-label">Empirical Model States</div><div class="kpi-value">{known_states_count} / {discretizer.num_states:,}</div></div>
    </div>
  </section>

  <section class="section-container" id="sec-envs">
    <div class="section-header"><span class="section-number">1</span><h2 class="section-title">Thông số 2 môi trường (Q02)</h2></div>
    <div class="card">
      <div class="table-responsive">
        <table>
          <thead><tr><th>Env ID</th><th>Observation</th><th>Action</th><th>Reward</th><th>Termination</th><th>Truncation</th></tr></thead>
          <tbody>{env_rows}</tbody>
        </table>
      </div>
      <div class="diff-box" style="margin-top: 16px;">
        <div class="diff-column" style="border-left-color: var(--accent-primary); background: var(--accent-glow);">
          <div class="diff-label">Giải thích chi tiết — CartPole-v1</div>
          <ul style="margin: 6px 0 0 18px; font-size: 13.5px; color: var(--text-primary);">
            <li><strong>Observation (4D liên tục):</strong> <code>cart_pos</code> (vị trí xe, m, <code>[-4.8, 4.8]</code>), <code>cart_vel</code> (vận tốc xe, m/s, <code>(-inf, inf)</code>), <code>pole_angle</code> (góc nghiêng gậy, rad, <code>±0.4189 ≈ ±24°</code>), <code>pole_angular_vel</code> (vận tốc góc, rad/s, <code>(-inf, inf)</code>).</li>
            <li><strong>Action (Discrete(2)):</strong> <code>0</code> = đẩy xe sang trái, <code>1</code> = đẩy xe sang phải.</li>
            <li><strong>Reward:</strong> Mỗi bước giữ gậy đứng nhận <code>+1</code> (kể cả bước kết thúc) → tối đa <code>500</code> điểm/episode.</li>
            <li><strong>Termination vs Truncation:</strong> <code>terminated=True</code> khi thua (<code>|cart_pos| &gt; 2.4 m</code> hoặc <code>|pole_angle| &gt; 12°</code>); <code>truncated=True</code> khi đạt trần <code>500</code> bước.</li>
          </ul>
        </div>
        <div class="diff-column" style="border-left-color: var(--success); background: var(--success-glow);">
          <div class="diff-label">Giải thích chi tiết — MountainCar-v0</div>
          <ul style="margin: 6px 0 0 18px; font-size: 13.5px; color: var(--text-primary);">
            <li><strong>Observation (2D liên tục):</strong> <code>position</code> (vị trí xe trên thung lũng, <code>[-1.2, 0.6]</code>) và <code>velocity</code> (vận tốc xe, <code>[-0.07, 0.07]</code>).</li>
            <li><strong>Action (Discrete(3)):</strong> <code>0</code> = đẩy sang trái, <code>1</code> = không tác động lực, <code>2</code> = đẩy sang phải.</li>
            <li><strong>Reward:</strong> Mỗi bước chưa tới đỉnh bị phạt <code>-1</code> → mục tiêu lên cờ càng nhanh càng tốt (càng ít âm).</li>
            <li><strong>Termination vs Truncation:</strong> <code>terminated=True</code> khi thắng (<code>position &gt;= 0.5</code> và <code>velocity &gt;= 0</code>); <code>truncated=True</code> khi hết <code>200</code> bước mà chưa tới đỉnh (tổng điểm = <code>-200</code>).</li>
          </ul>
        </div>
      </div>
    </div>
  </section>

  <section class="section-container" id="sec-steps">
    <div class="section-header"><span class="section-number">2</span><h2 class="section-title">Visualize hoạt động từng bước của 2 môi trường (Step-by-Step)</h2></div>
    <div class="card">
      <div class="diff-box">
        <div class="diff-column danger"><div class="diff-label">Random Agent</div><div>Chọn hành động ngẫu nhiên không dựa vào trạng thái → gậy nghiêng nhanh vượt ±12° (CartPole) hoặc xe lắc ở đáy dốc (MountainCar).</div></div>
        <div class="diff-column success"><div class="diff-label">DP Policy (VI)</div><div>Dựa trên bảng giá trị tối ưu <code>V*(s)</code> để đẩy xe giữ cân bằng gậy lâu dài trên CartPole.</div></div>
      </div>
      <div class="gif-grid">
        <div class="gif-card">
          <img src="{cp_rand_gif_uri}" alt="CartPole Random GIF" onclick="openModal(this)" />
          <div class="caption">CartPole-v1 — Random Agent (len={cp_rand_trace.episode_length}, R={cp_rand_trace.episode_return:.0f})</div>
        </div>
        <div class="gif-card">
          <img src="{cp_vi_gif_uri}" alt="CartPole VI GIF" onclick="openModal(this)" />
          <div class="caption">CartPole-v1 — VI Policy (len={cp_vi_trace.episode_length}, R={cp_vi_trace.episode_return:.0f})</div>
        </div>
        <div class="gif-card">
          <img src="{mc_rand_gif_uri}" alt="MountainCar Random GIF" onclick="openModal(this)" />
          <div class="caption">MountainCar-v0 — Random Agent (len={mc_rand_trace.episode_length}, R={mc_rand_trace.episode_return:.0f})</div>
        </div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cp_traj_uri}" alt="CartPole Step-by-Step Trajectory" onclick="openModal(this)" />
        <div class="callout"><strong>Cách đọc biểu đồ CartPole:</strong> Đường đỏ (Random) nghiêng vượt ngưỡng <code>±12°</code> chỉ sau vài chục bước. Đường xanh (VI Policy) giữ góc quanh <code>0°</code> nên điểm cộng dồn tăng dài hơn hẳn (bấm vào ảnh để phóng to).</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cp_rand_kf_uri}" alt="CartPole Random Keyframes" onclick="openModal(this)" />
        <div class="callout"><strong>Keyframes CartPole (Random):</strong> 6 khung hình từ lúc bắt đầu đến lúc gậy ngã vì chọn hành động ngẫu nhiên.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cp_dp_kf_uri}" alt="CartPole VI Keyframes" onclick="openModal(this)" />
        <div class="callout"><strong>Keyframes CartPole (VI Policy):</strong> Xe giữ gậy cân bằng ổn định qua nhiều bước thời gian.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{mc_traj_uri}" alt="MountainCar Step-by-Step Trajectory" onclick="openModal(this)" />
        <div class="callout"><strong>Cách đọc biểu đồ MountainCar:</strong> Xe ô tô dao động quanh đáy thung lũng (<code>x ≈ -0.5</code>), không đủ động lượng chạm lá cờ đỏ (<code>x = 0.5</code>) nên điểm giảm đều xuống <code>-200</code>.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{mc_kf_uri}" alt="MountainCar Keyframes" onclick="openModal(this)" />
        <div class="callout"><strong>Keyframes MountainCar:</strong> Chiếc xe ô tô di chuyển trên sườn thung lũng nhưng không vượt dốc được với Random Agent.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{mc_phase_uri}" alt="MountainCar Phase Portrait" onclick="openModal(this)" />
        <div class="callout"><strong>Phase Portrait MountainCar (Position vs Velocity):</strong> Quỹ đạo xoáy quanh vùng giữa <code>[-0.6, -0.4]</code> chứng tỏ xe không tích lũy đủ động lượng để vươn tới vạch đỏ <code>x = 0.5</code>.</div>
      </div>
    </div>
  </section>

  <section class="section-container" id="sec-baseline">
    <div class="section-header"><span class="section-number">3</span><h2 class="section-title">Random Agent Baseline (Q03)</h2></div>
    <div class="card">
      <div class="image-container">
        <img class="report-img" src="{base_cp_uri}" alt="Baseline CartPole" onclick="openModal(this)" />
        <div class="callout"><strong>CartPole Baseline:</strong> Đường trung bình trượt nằm ngang (~20–25 điểm), chứng tỏ Random Agent không học và không hội tụ.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{base_mc_uri}" alt="Baseline MountainCar" onclick="openModal(this)" />
        <div class="callout"><strong>MountainCar Baseline:</strong> Gần như mọi episode đều chạm trần 200 bước với điểm <code>-200</code>.</div>
      </div>
    </div>
  </section>

  <section class="section-container" id="sec-dp">
    <div class="section-header"><span class="section-number">4</span><h2 class="section-title">State Discretization &amp; Model-Based DP (Q04A–D)</h2></div>
    <div class="card">
      <p style="margin-bottom: 12px;">Empirical MDP: <strong>{validation.known_row_count:,}</strong> known (s, a) pairs, <strong>{model.successor_indices.size:,}</strong> edges, memory <strong>{model_bytes / 1024:.1f} KiB</strong>, valid=<strong>{validation.is_valid}</strong>.</p>
      <div class="table-responsive">
        <table>
          <thead><tr><th>Chỉ số tài nguyên &amp; Hội tụ</th><th>Value Iteration (VI)</th><th>Policy Iteration (PI)</th></tr></thead>
          <tbody>{planning_rows}</tbody>
        </table>
      </div>
      <div class="image-container">
        <img class="report-img" src="{disc_uri}" alt="Discretization" onclick="openModal(this)" />
        <div class="callout"><strong>Lưới rời rạc hóa 4D:</strong> Minh họa mặt cắt Position × Angle (10×10), các mốc chia biên và độ bùng nổ số trạng thái theo hàm mũ <code>N = k^4</code>.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{tradeoff_uri}" alt="Discretization Trade-off" onclick="openModal(this)" />
        <div class="callout"><strong>Trade-off số bins (5 vs 10 vs 15):</strong> Chia quá mịn (15 bins = 50,625 states) khiến tỷ lệ ô trống tăng vọt, tốn thời gian tính toán mà điểm trung bình thực tế lại giảm vì thiếu mẫu!</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cov_uri}" alt="Sampling Coverage & Heatmap" onclick="openModal(this)" />
        <div class="callout"><strong>Độ phủ dữ liệu &amp; Heatmap mật độ mẫu:</strong> (Trái) Tốc độ tăng số state/pair/edge theo sample budget; (Phải) Mật độ mẫu tập trung dày ở tâm, các ô xám xung quanh chưa từng được Random Agent thăm tới.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{pred_acc_uri}" alt="Model Prediction Accuracy" onclick="openModal(this)" />
        <div class="callout"><strong>Độ chính xác của Empirical Model trên tập Held-out:</strong> Càng nhiều transitions, tỷ lệ cặp <code>(s, a)</code> được phủ và tỷ lệ đoán trúng trạng thái tiếp theo càng tăng cao.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{dp_map_uri}" alt="DP Value & Policy Map" onclick="openModal(this)" />
        <div class="callout"><strong>Bản đồ Value Function V*(s) &amp; Policy π*(s):</strong> (Trái) Vùng trung tâm màu sáng có giá trị kỳ vọng cao nhất; (Phải) Xu hướng chọn hành động Đẩy Trái (0) vs Đẩy Phải (1) theo vị trí xe và góc gậy.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{dp_conv_uri}" alt="DP Convergence" onclick="openModal(this)" />
        <div class="callout"><strong>Hội tụ VI vs PI:</strong> Sai số Bellman giảm dần về 0 qua các vòng lặp.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{res_cmp_uri}" alt="DP Resource Comparison" onclick="openModal(this)" />
        <div class="callout"><strong>So sánh tài nguyên VI vs PI:</strong> Đối chiếu trực quan Wall Time, CPU Time, Peak RAM và tổng số lượt Bellman backup / xử lý edge trên cùng model.</div>
      </div>
    </div>
  </section>

  <section class="section-container" id="sec-eval">
    <div class="section-header"><span class="section-number">5</span><h2 class="section-title">Đánh giá và So sánh Policy (Q04E &amp; Q05)</h2></div>
    <div class="card">
      <div class="table-responsive">
        <table>
          <thead><tr><th>Policy</th><th>Episodes</th><th>Mean ± Std Return</th><th>Median</th><th>Min / Max</th><th>Fallback Rate</th></tr></thead>
          <tbody>{eval_rows}</tbody>
        </table>
      </div>
      <div class="image-container">
        <img class="report-img" src="{fb_loc_uri}" alt="Fallback Locations Map" onclick="openModal(this)" />
        <div class="callout"><strong>Bản đồ vị trí Fallback trong Rollout:</strong> Các dấu <code>X</code> đỏ là những trạng thái chưa có mẫu trong model nên DP Policy phải fallback sang chọn ngẫu nhiên — giải thích vì sao điểm trung bình chưa đạt tuyệt đối 500.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cmp_mean_uri}" alt="Mean Return Comparison" onclick="openModal(this)" />
        <div class="callout"><strong>So sánh điểm trung bình:</strong> VI và PI đạt điểm vượt trội hoàn toàn so với Random Agent.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cmp_dist_uri}" alt="Distribution Comparison" onclick="openModal(this)" />
        <div class="callout"><strong>Phân phối điểm (Boxplot):</strong> Thể hiện khoảng biến thiên (min/median/max) và độ ổn định qua 100 episodes.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cmp_hist_uri}" alt="Episode Return Histogram" onclick="openModal(this)" />
        <div class="callout"><strong>Histogram phân phối Return:</strong> So sánh tần suất đạt điểm cao giữa Random, Value Iteration và Policy Iteration.</div>
      </div>
      <div class="image-container">
        <img class="report-img" src="{cmp_traces_uri}" alt="Episode Return Traces" onclick="openModal(this)" />
        <div class="callout"><strong>Diễn biến điểm từng episode:</strong> Đối chiếu trực tiếp từng tập trong 100 episodes đánh giá công bằng giữa Random, VI và PI.</div>
      </div>
    </div>
  </section>
</main>

<div id="imgModal" class="modal" onclick="closeModal()">
  <span class="modal-close">&times;</span>
  <img class="modal-content" id="modalImg" />
  <div class="modal-caption" id="modalCaption"></div>
</div>

<script>
  function toggleTheme() {{
    const body = document.body;
    const btn = document.getElementById('themeBtn');
    body.classList.toggle('light-mode');
    btn.textContent = body.classList.contains('light-mode') ? '🌙 Dark Mode' : '☀️ Light Mode';
  }}
  function openModal(el) {{
    document.getElementById('imgModal').style.display = 'flex';
    document.getElementById('modalImg').src = el.src;
    document.getElementById('modalCaption').textContent = el.alt || '';
  }}
  function closeModal() {{
    document.getElementById('imgModal').style.display = 'none';
  }}
</script>
</body>
</html>
"""

    html_path = output_dir / "lab1_report.html"
    html_path.write_text(html_content, encoding="utf-8")
    return Lab1ReportArtifacts(html_path=html_path, asset_paths=tuple(saved_assets))


def extract_notebook_report_html(
    notebook_path: Path,
    start_cell_index: int = 10,
    include_markdown_body: bool = False,
    include_images: bool = False,
) -> tuple[str, list[tuple[str, str]]]:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    chunks: list[str] = []
    nav_items: list[tuple[str, str]] = []
    current_open = False

    def _close_section() -> None:
        nonlocal current_open
        if current_open:
            chunks.append("</div></section>")
            current_open = False

    for cell in cells[start_cell_index:]:
        cell_type = cell.get("cell_type")
        source = "".join(cell.get("source", []))
        if cell_type == "markdown":
            stripped = source.strip()
            if not stripped:
                continue
            m = re.match(r"^##\s+(N\d+)\s*[·\-:]\s*(.+)", stripped.splitlines()[0])
            if m:
                sec_code = m.group(1)
                sec_title = m.group(2).strip()
                if not include_markdown_body and sec_code in ("N12", "N13"):
                    _close_section()
                    continue
                _close_section()
                sec_id = f"sec-nb-{sec_code.lower()}"
                nav_items.append((sec_id, sec_code))
                chunks.append(
                    f'<section class="section-container" id="{escape(sec_id)}">'
                    f'<div class="section-header"><span class="section-number">{escape(sec_code)}</span>'
                    f'<h2 class="section-title">{escape(sec_title)}</h2></div>'
                    f'<div class="card">'
                )
                current_open = True
                if include_markdown_body:
                    rest = "\n".join(stripped.splitlines()[1:]).strip()
                    if rest:
                        body_html = markdown.markdown(rest, extensions=["tables", "fenced_code"])
                        chunks.append(f'<div class="nb-md">{body_html}</div>')
            elif include_markdown_body:
                if not current_open:
                    chunks.append('<section class="section-container"><div class="card">')
                    current_open = True
                body_html = markdown.markdown(stripped, extensions=["tables", "fenced_code"])
                chunks.append(f'<div class="nb-md">{body_html}</div>')
        elif cell_type == "code":
            outputs = cell.get("outputs", [])
            if not outputs:
                continue
            if not current_open:
                chunks.append('<section class="section-container"><div class="card">')
                current_open = True
            for out in outputs:
                ot = out.get("output_type")
                if ot in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "text/html" in data:
                        raw_html = "".join(data["text/html"])
                        chunks.append(f'<div class="table-responsive nb-output-html">{raw_html}</div>')
                    elif include_images and "image/png" in data:
                        png_b64 = "".join(data["image/png"]).replace("\n", "")
                        chunks.append(
                            f'<div class="image-container">'
                            f'<img class="report-img" src="data:image/png;base64,{png_b64}" alt="Notebook Output Figure" onclick="openModal(this)" />'
                            f'</div>'
                        )
                elif ot == "stream":
                    text = "".join(out.get("text", []))
                    if text.strip():
                        chunks.append(f'<pre class="nb-stream">{escape(text)}</pre>')

    _close_section()
    return "\n".join(chunks), nav_items


def inject_notebook_sections_into_html(
    html_path: Path,
    notebook_path: Path,
    start_cell_index: int = 10,
) -> Path:
    html_text = html_path.read_text(encoding="utf-8")
    nb_html, nav_items = extract_notebook_report_html(notebook_path, start_cell_index=start_cell_index)

    nb_css = """
  .nb-md { margin: 12px 0; color: var(--text-primary); font-size: 14.5px; }
  .nb-md h3 { margin: 18px 0 8px; font-size: 17px; color: var(--accent-primary); border-left: 3px solid var(--accent-primary); padding-left: 10px; }
  .nb-md h4 { margin: 14px 0 6px; font-size: 15px; color: var(--text-primary); }
  .nb-md ul, .nb-md ol { margin: 6px 0 10px 22px; }
  .nb-md p { margin: 6px 0; }
  .nb-md code { background: rgba(148, 163, 184, 0.16); padding: 1px 5px; border-radius: 4px; font-size: 13px; }
  .nb-md pre { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 13px; }
  .nb-output-html { margin: 14px 0; padding: 4px; }
  .nb-output-html table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  .nb-output-html img { max-width: 100%; border-radius: 8px; cursor: pointer; }
  .nb-stream { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 12.5px; color: var(--text-primary); margin: 10px 0; }
"""
    if ".nb-output-html" not in html_text:
        html_text = html_text.replace("</style>", nb_css + "\n</style>", 1)

    start_marker = "<!-- NB_SECTIONS_START -->"
    end_marker = "<!-- NB_SECTIONS_END -->"
    block = (
        f"{start_marker}\n"
        f'<div class="section-container" style="margin-top: 32px;">'
        f'<div class="callout" style="font-size: 15px;">'
        f'<strong>Phụ lục bảng số liệu &amp; biểu đồ từ Notebook (N04 → N11):</strong> '
        f'Toàn bộ bảng DataFrame/HTML và output trực quan được trích xuất trực tiếp từ <code>lab1_reinforcement_learning_baseline.ipynb</code> (khớp 100% số liệu).'
        f'</div></div>\n'
        f"{nb_html}\n"
        f"{end_marker}"
    )

    if start_marker in html_text and end_marker in html_text:
        html_text = re.sub(
            rf"{re.escape(start_marker)}.*?{re.escape(end_marker)}",
            lambda _: block,
            html_text,
            flags=re.DOTALL,
        )
    else:
        html_text = html_text.replace("</main>", block + "\n</main>", 1)

    html_text = re.sub(r'<a class="nav-pill" href="#sec-nb-n\d+">N\d+</a>', "", html_text)
    nav_pills = "".join(
        f'<a class="nav-pill" href="#{escape(sec_id)}">{escape(sec_code)}</a>'
        for sec_id, sec_code in nav_items
    )
    if nav_pills:
        html_text = html_text.replace("</nav>", nav_pills + "\n    </nav>", 1)

    html_path.write_text(html_text, encoding="utf-8")
    return html_path


def build_html_report_from_notebook(
    notebook_path: Path,
    output_html_path: Path,
    include_sections: tuple[str, ...] = ("N01", "N02", "N03", "N04", "N05", "N06", "N07", "N08", "N09", "N10", "N11"),
) -> Path:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])

    q02_guide_html = """
      <div class="diff-box" style="margin-top: 16px;">
        <div class="diff-column" style="border-left-color: var(--accent-primary); background: var(--accent-glow);">
          <div class="diff-label">Giải thích chi tiết — CartPole-v1</div>
          <ul style="margin: 6px 0 0 18px; font-size: 13.5px; color: var(--text-primary);">
            <li><strong>Observation (4D liên tục):</strong> <code>cart_pos</code> (vị trí xe, m, <code>[-4.8, 4.8]</code>), <code>cart_vel</code> (vận tốc xe, m/s, <code>(-inf, inf)</code>), <code>pole_angle</code> (góc nghiêng gậy, rad, <code>±0.4189 ≈ ±24°</code>), <code>pole_angular_vel</code> (vận tốc góc, rad/s, <code>(-inf, inf)</code>).</li>
            <li><strong>Action (Discrete(2)):</strong> <code>0</code> = đẩy xe sang trái, <code>1</code> = đẩy xe sang phải.</li>
            <li><strong>Reward:</strong> Mỗi bước giữ gậy đứng nhận <code>+1</code> (kể cả bước kết thúc) → tối đa <code>500</code> điểm/episode.</li>
            <li><strong>Termination vs Truncation:</strong> <code>terminated=True</code> khi thua (<code>|cart_pos| &gt; 2.4 m</code> hoặc <code>|pole_angle| &gt; 12°</code>); <code>truncated=True</code> khi đạt trần <code>500</code> bước.</li>
          </ul>
        </div>
        <div class="diff-column" style="border-left-color: var(--success); background: var(--success-glow);">
          <div class="diff-label">Giải thích chi tiết — MountainCar-v0</div>
          <ul style="margin: 6px 0 0 18px; font-size: 13.5px; color: var(--text-primary);">
            <li><strong>Observation (2D liên tục):</strong> <code>position</code> (vị trí xe trên thung lũng, <code>[-1.2, 0.6]</code>) và <code>velocity</code> (vận tốc xe, <code>[-0.07, 0.07]</code>).</li>
            <li><strong>Action (Discrete(3)):</strong> <code>0</code> = đẩy sang trái, <code>1</code> = không tác động lực, <code>2</code> = đẩy sang phải.</li>
            <li><strong>Reward:</strong> Mỗi bước chưa tới đỉnh bị phạt <code>-1</code> → mục tiêu lên cờ càng nhanh càng tốt (càng ít âm).</li>
            <li><strong>Termination vs Truncation:</strong> <code>terminated=True</code> khi thắng (<code>position &gt;= 0.5</code> và <code>velocity &gt;= 0</code>); <code>truncated=True</code> khi hết <code>200</code> bước mà chưa tới đỉnh (tổng điểm = <code>-200</code>).</li>
          </ul>
        </div>
      </div>
"""

    sections_html: list[str] = []
    nav_items: list[tuple[str, str]] = []
    current_code: str | None = None
    current_open = False
    total_tables = 0
    total_images = 0

    def _close_section() -> None:
        nonlocal current_open, current_code
        if current_open:
            if current_code == "N02":
                sections_html.append(q02_guide_html)
            sections_html.append("</div></section>")
            current_open = False
            current_code = None

    for cell in cells:
        cell_type = cell.get("cell_type")
        source = "".join(cell.get("source", []))
        if cell_type == "markdown":
            stripped = source.strip()
            if not stripped:
                continue
            m = re.match(r"^##\s+(N\d+)\s*[·\-:]\s*(.+)", stripped.splitlines()[0])
            if m:
                sec_code = m.group(1)
                sec_title = m.group(2).strip()
                if sec_code not in include_sections:
                    _close_section()
                    continue
                _close_section()
                current_code = sec_code
                sec_id = f"sec-{sec_code.lower()}"
                nav_items.append((sec_id, sec_code))
                sections_html.append(
                    f'<section class="section-container" id="{escape(sec_id)}">'
                    f'<div class="section-header"><span class="section-number">{escape(sec_code)}</span>'
                    f'<h2 class="section-title">{escape(sec_title)}</h2></div>'
                    f'<div class="card">'
                )
                current_open = True
        elif cell_type == "code" and current_open:
            for out in cell.get("outputs", []):
                ot = out.get("output_type")
                if ot in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "text/html" in data:
                        raw_html = "".join(data["text/html"])
                        total_tables += 1
                        sections_html.append(f'<div class="table-responsive nb-output-html">{raw_html}</div>')
                    elif "image/png" in data:
                        png_b64 = "".join(data["image/png"]).replace("\n", "")
                        total_images += 1
                        sections_html.append(
                            f'<div class="image-container">'
                            f'<img class="report-img" src="data:image/png;base64,{png_b64}" alt="{escape(current_code or "")} Figure {total_images}" onclick="openModal(this)" />'
                            f'</div>'
                        )
                elif ot == "stream":
                    text = "".join(out.get("text", []))
                    if text.strip():
                        sections_html.append(f'<pre class="nb-stream">{escape(text)}</pre>')

    _close_section()

    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    nav_pills = "".join(
        f'<a class="nav-pill" href="#{escape(sec_id)}">{escape(sec_code)}</a>'
        for sec_id, sec_code in nav_items
    )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Lab 1 — Reinforcement Learning Report (N01 → N11)</title>
<style>
  :root {{
    --bg-primary: #0b0f19;
    --bg-secondary: #111827;
    --bg-card: #1e293b;
    --border-color: #334155;
    --border-highlight: #475569;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --accent-primary: #38bdf8;
    --accent-glow: rgba(56, 189, 248, 0.15);
    --success: #10b981;
    --success-glow: rgba(16, 185, 129, 0.16);
    --warning: #f59e0b;
    --warning-glow: rgba(245, 158, 11, 0.16);
    --danger: #ef4444;
    --danger-glow: rgba(239, 68, 68, 0.16);
    --purple: #a855f7;
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 16px;
    --radius-xl: 22px;
    --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.35);
    --shadow-lg: 0 10px 25px rgba(0, 0, 0, 0.45);
  }}
  .light-mode {{
    --bg-primary: #f1f5f9;
    --bg-secondary: #ffffff;
    --bg-card: #ffffff;
    --border-color: #cbd5e1;
    --border-highlight: #94a3b8;
    --text-primary: #0f172a;
    --text-secondary: #334155;
    --text-muted: #64748b;
    --accent-primary: #0284c7;
    --accent-glow: rgba(2, 132, 199, 0.12);
    --success: #059669;
    --success-glow: rgba(5, 150, 105, 0.12);
    --warning: #d97706;
    --warning-glow: rgba(217, 119, 6, 0.12);
    --danger: #dc2626;
    --danger-glow: rgba(220, 38, 38, 0.12);
    --purple: #7c3aed;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg-primary); color: var(--text-primary); line-height: 1.6; font-size: 15px; transition: background-color 0.25s, color 0.25s; }}
  header.top-header {{ position: sticky; top: 0; z-index: 100; background: rgba(17, 24, 39, 0.92); backdrop-filter: blur(12px); border-bottom: 1px solid var(--border-color); }}
  .light-mode header.top-header {{ background: rgba(255, 255, 255, 0.94); }}
  .header-container {{ max-width: 1280px; margin: 0 auto; padding: 12px 24px; display: flex; align-items: center; justify-content: space-between; gap: 14px; }}
  .header-brand {{ display: flex; align-items: center; gap: 10px; flex-shrink: 0; }}
  .brand-badge {{ width: 36px; height: 36px; border-radius: var(--radius-sm); background: linear-gradient(135deg, #0284c7, #38bdf8); display: flex; align-items: center; justify-content: center; color: #fff; font-weight: 800; font-size: 14px; }}
  .brand-title {{ font-size: 14px; font-weight: 700; color: var(--text-primary); }}
  .brand-subtitle {{ font-size: 10.5px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .top-nav {{ display: flex; align-items: center; gap: 4px; overflow-x: auto; scrollbar-width: none; }}
  .top-nav::-webkit-scrollbar {{ display: none; }}
  .nav-pill {{ padding: 6px 10px; color: var(--text-secondary); text-decoration: none; font-size: 12px; font-weight: 600; border-radius: 999px; white-space: nowrap; transition: 0.2s; }}
  .nav-pill:hover, .nav-pill.active {{ background: var(--bg-card); color: var(--accent-primary); }}
  .theme-toggle-btn {{ background: var(--bg-card); border: 1px solid var(--border-color); color: var(--text-primary); padding: 6px 12px; border-radius: var(--radius-sm); cursor: pointer; font-size: 12px; font-weight: 600; flex-shrink: 0; }}
  main.main-content {{ max-width: 1280px; margin: 0 auto; padding: 28px 24px 80px; }}
  .hero-banner {{ background: linear-gradient(135deg, rgba(30, 41, 59, 0.96), rgba(15, 23, 42, 0.98)); border: 1px solid var(--border-highlight); border-radius: var(--radius-xl); padding: 30px 34px; margin-bottom: 30px; box-shadow: var(--shadow-lg); }}
  .light-mode .hero-banner {{ background: linear-gradient(135deg, #ffffff, #eff6ff); border-color: #cbd5e1; box-shadow: 0 4px 18px rgba(15, 23, 42, 0.08); }}
  .hero-title {{ font-size: 26px; font-weight: 800; margin-bottom: 8px; color: var(--text-primary); }}
  .hero-description {{ font-size: 14px; color: var(--text-secondary); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-top: 18px; }}
  .kpi-card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-top: 4px solid var(--accent-primary); border-radius: var(--radius-md); padding: 14px 18px; }}
  .kpi-label {{ font-size: 11.5px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpi-value {{ font-size: 22px; font-weight: 800; color: var(--text-primary); margin-top: 4px; }}
  .section-container {{ margin-bottom: 36px; scroll-margin-top: 74px; }}
  .section-header {{ display: flex; align-items: center; gap: 12px; margin-bottom: 14px; padding-bottom: 8px; border-bottom: 1px solid var(--border-color); }}
  .section-number {{ min-width: 44px; height: 32px; padding: 0 10px; background: var(--accent-glow); border: 1px solid var(--accent-primary); border-radius: var(--radius-sm); display: inline-flex; align-items: center; justify-content: center; font-size: 13px; font-weight: 800; color: var(--accent-primary); }}
  .section-title {{ font-size: 20px; font-weight: 800; color: var(--text-primary); }}
  .card {{ background: var(--bg-secondary); border: 1px solid var(--border-color); border-radius: var(--radius-lg); padding: 22px; margin-bottom: 18px; box-shadow: var(--shadow-md); }}
  .table-responsive {{ overflow-x: auto; margin: 14px 0; border-radius: var(--radius-md); border: 1px solid var(--border-color); padding: 6px; }}
  .nb-output-html table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; text-align: left; }}
  .nb-output-html th {{ background: linear-gradient(90deg, #1e293b, #334155); color: #ffffff; font-weight: 700; padding: 10px 12px; white-space: nowrap; }}
  .nb-output-html td {{ padding: 9px 12px; border-bottom: 1px solid var(--border-color); color: var(--text-secondary); }}
  .nb-output-html img {{ max-width: 100%; border-radius: var(--radius-sm); cursor: pointer; background: #fff; }}
  .nb-stream {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 12px 16px; overflow-x: auto; font-size: 13px; color: var(--text-primary); margin: 10px 0; }}
  .image-container {{ margin: 16px 0; background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 12px; text-align: center; }}
  .report-img {{ width: 100%; max-width: 1180px; border-radius: var(--radius-sm); cursor: pointer; background: #ffffff; }}
  .diff-box {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
  .diff-column {{ background: var(--bg-card); border-radius: var(--radius-sm); padding: 14px; border-left: 4px solid var(--border-color); }}
  .diff-label {{ font-size: 12px; font-weight: 800; text-transform: uppercase; margin-bottom: 4px; }}
  .modal {{ display: none; position: fixed; z-index: 1000; left: 0; top: 0; width: 100%; height: 100%; background: rgba(0, 0, 0, 0.88); backdrop-filter: blur(6px); justify-content: center; align-items: center; flex-direction: column; }}
  .modal-content {{ max-width: 94vw; max-height: 88vh; border-radius: var(--radius-md); background: #fff; }}
  .modal-caption {{ color: #f8fafc; margin-top: 12px; font-size: 14px; }}
  .modal-close {{ position: absolute; top: 20px; right: 32px; color: #f8fafc; font-size: 36px; cursor: pointer; font-weight: bold; }}
</style>
</head>
<body class="light-mode">
<header class="top-header">
  <div class="header-container">
    <div class="header-brand">
      <div class="brand-badge">RL</div>
      <div>
        <div class="brand-title">Lab 1 Report (N01 → N11)</div>
        <div class="brand-subtitle">Synced 1:1 with Notebook</div>
      </div>
    </div>
    <nav class="top-nav">
      <a class="nav-pill active" href="#sec-overview">Overview</a>
      {nav_pills}
    </nav>
    <button class="theme-toggle-btn" id="themeBtn" onclick="toggleTheme()">🌙 Dark Mode</button>
  </div>
</header>

<main class="main-content">
  <section class="hero-banner" id="sec-overview">
    <h1 class="hero-title">LAB 1 — NỀN TẢNG REINFORCEMENT LEARNING</h1>
    <p class="hero-description">Bố cục đồng bộ 1:1 theo đúng thứ tự <code>N01 → N11</code> của <code>lab1_reinforcement_learning_baseline.ipynb</code> · Generated: {escape(now_str)}</p>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Số mục (Sections)</div><div class="kpi-value">{len(nav_items)} (N01→N11)</div></div>
      <div class="kpi-card" style="border-top-color: var(--success);"><div class="kpi-label">Bảng số liệu &amp; GIF HTML</div><div class="kpi-value">{total_tables}</div></div>
      <div class="kpi-card" style="border-top-color: var(--purple);"><div class="kpi-label">Biểu đồ PNG (bấm phóng to)</div><div class="kpi-value">{total_images}</div></div>
    </div>
  </section>

  {"".join(sections_html)}
</main>

<div id="imgModal" class="modal" onclick="closeModal()">
  <span class="modal-close">&times;</span>
  <img class="modal-content" id="modalImg" />
  <div class="modal-caption" id="modalCaption"></div>
</div>

<script>
  function toggleTheme() {{
    const body = document.body;
    const btn = document.getElementById('themeBtn');
    body.classList.toggle('light-mode');
    btn.textContent = body.classList.contains('light-mode') ? '🌙 Dark Mode' : '☀️ Light Mode';
  }}
  function openModal(el) {{
    document.getElementById('imgModal').style.display = 'flex';
    document.getElementById('modalImg').src = el.src;
    document.getElementById('modalCaption').textContent = el.alt || '';
  }}
  function closeModal() {{
    document.getElementById('imgModal').style.display = 'none';
  }}
</script>
</body>
</html>
"""
    output_html_path.write_text(html_content, encoding="utf-8")
    return output_html_path
