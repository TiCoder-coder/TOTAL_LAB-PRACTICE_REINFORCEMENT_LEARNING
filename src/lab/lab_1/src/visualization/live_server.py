"""Local interactive live server for Lab 1: real-time Training (Sampling + VI/PI) and Inference."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import webbrowser
from typing import Any

import numpy as np

if not __package__:
    _repo_root = str(Path(__file__).resolve().parents[5])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from src.lab.lab_1.config.discretization_config import DiscretizationConfig
from src.lab.lab_1.config.dynamic_programming_config import DPConfig
from src.lab.lab_1.config.environment_config import EnvironmentConfig
from src.lab.lab_1.src.dynamic_programming.policy_iteration import policy_iteration
from src.lab.lab_1.src.dynamic_programming.value_iteration import value_iteration
from src.lab.lab_1.src.environments.factory import make_environment
from src.lab.lab_1.src.mdp.discretization import build_discretizer
from src.lab.lab_1.src.mdp.empirical import estimate_empirical_mdp
from src.lab.lab_1.src.mdp.sampling.coverage import compute_coverage
from src.lab.lab_1.src.mdp.sampling.encoding import encode_transitions
from src.lab.lab_1.src.contracts import RawTransition, RunMetadata, SamplingResult


class _LiveState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "idle"
        self.stage = "Chưa huấn luyện — bấm ▶ Bắt đầu Train thật"
        self.progress = 0
        self.error: str | None = None
        self.discretizer = None
        self.vi_policy: np.ndarray | None = None
        self.pi_policy: np.ndarray | None = None
        self.summary: dict[str, Any] = {}
        self.vi_residuals: list[float] = []
        self.pi_residuals: list[float] = []
        self.live_frame: dict[str, Any] | None = None
        self.grid_visits: list[list[int]] = [[0] * 10 for _ in range(10)]


STATE = _LiveState()


def _run_training_job(sample_cap: int) -> None:
    try:
        t0 = time.perf_counter()
        with STATE.lock:
            STATE.status = "running"
            STATE.error = None
            STATE.progress = 5
            STATE.stage = f"1/4 · Live Sampling Monitoring: Agent đang tương tác thật trên CartPole-v1..."
            STATE.summary = {}
            STATE.vi_residuals = []
            STATE.pi_residuals = []
            STATE.live_frame = None
            STATE.grid_visits = [[0] * 10 for _ in range(10)]

        disc_cfg = DiscretizationConfig()
        checkpoints = tuple(c for c in (10_000, 50_000, 100_000) if c < sample_cap) + (sample_cap,)
        dp_cfg = DPConfig(sampling_checkpoints=checkpoints, sampling_hard_cap=sample_cap)
        env_cfg = EnvironmentConfig()

        discretizer = build_discretizer(disc_cfg)

        # Real continuous live sampling from 1 -> sample_cap (zero freeze!)
        mon_env = make_environment("CartPole-v1", env_cfg)
        mon_rng = np.random.default_rng(42)
        grid = np.zeros((10, 10), dtype=np.int64)
        raw_transitions: list[RawTransition] = []
        obs, _ = mon_env.reset(seed=42)
        ep_num = 1
        ep_step = 0
        ui_interval = max(250, sample_cap // 180)
        try:
            for step_total in range(1, sample_cap + 1):
                act = int(mon_rng.integers(0, 2))
                prev_obs = obs.copy()
                b0, _, b2, _ = discretizer.encode_tuple(prev_obs)
                grid[b2, b0] += 1
                next_obs, r, term, trunc, _ = mon_env.step(act)
                ep_step += 1
                done = bool(term or trunc)
                raw_transitions.append(
                    RawTransition(
                        env_id="CartPole-v1",
                        policy_id="random",
                        episode_index=ep_num - 1,
                        step_index=ep_step - 1,
                        observation=prev_obs,
                        action=act,
                        reward=float(r),
                        next_observation=next_obs.copy(),
                        terminated=bool(term),
                        truncated=bool(trunc),
                        reset_seed=42,
                        action_seed=42,
                    )
                )
                # Smooth slow motion for first 120 steps, then live high-speed updates all the way to sample_cap
                if step_total <= 120 or step_total % ui_interval == 0 or step_total == sample_cap:
                    with STATE.lock:
                        STATE.progress = 5 + int(50 * step_total / sample_cap)
                        STATE.stage = (
                            f"1/4 · Live Sampling: {step_total:,} / {sample_cap:,} transitions "
                            f"(Ep #{ep_num:,}, step {ep_step})"
                        )
                        STATE.live_frame = {
                            "ep": ep_num,
                            "t": ep_step,
                            "x": round(float(next_obs[0]), 4),
                            "theta": round(float(next_obs[2]), 4),
                            "act": act,
                            "done": done,
                        }
                        STATE.grid_visits = grid.tolist()
                        STATE.summary["total_transitions"] = step_total
                    if step_total <= 120:
                        time.sleep(0.015)
                if done:
                    obs, _ = mon_env.reset()
                    ep_num += 1
                    ep_step = 0
                else:
                    obs = next_obs
        finally:
            mon_env.close()

        with STATE.lock:
            STATE.progress = 58
            STATE.stage = "2/4 · Đang mã hóa & dựng Empirical MDP P(s'|s,a), R(s,a)..."

        encoded = encode_transitions(raw_transitions, discretizer)
        cov = compute_coverage(encoded, discretizer, 2, dp_cfg)
        meta = RunMetadata(
            run_id="live_demo_sampling",
            timestamp="live",
            python_version=sys.version.split()[0],
            library_versions={},
            configuration={"action_count": 2, "sampling_hard_cap": sample_cap},
            configuration_fingerprint=dp_cfg.fingerprint(),
            seed_streams={"sampling": (42,)},
            environment_ids=("CartPole-v1",),
            execution_status="completed",
            stop_reason="sample_cap_reached",
            source_revision="local",
        )
        samples = SamplingResult(
            transitions=encoded,
            coverage=cov,
            spec_fingerprint=discretizer.fingerprint,
            environment_id="CartPole-v1",
            sample_cap=sample_cap,
            collection_cutoff=True,
            run_metadata=meta,
        )
        model = estimate_empirical_mdp(samples, discretizer, action_count=2)

        with STATE.lock:
            STATE.progress = 68
            STATE.stage = "3/4 · Đã dựng Empirical MDP — đang chạy Value Iteration..."
            STATE.summary.update({
                "sample_cap": sample_cap,
                "total_transitions": int(cov.total_transitions),
                "observed_states": int(cov.unique_ordinary_states),
                "known_pairs": int(cov.unique_state_action_pairs),
                "successor_edges": int(cov.successor_edges),
                "unsupported_pct": round(float(cov.unsupported_state_percentage), 2),
            })

        vi_res = value_iteration(model, dp_cfg)
        vi_hist = vi_res.residual_history
        stride = max(1, len(vi_hist) // 180)
        vi_curve = [float(x) for x in vi_hist[::stride]]
        if len(vi_hist) and vi_curve[-1] != float(vi_hist[-1]):
            vi_curve.append(float(vi_hist[-1]))

        with STATE.lock:
            STATE.progress = 80
            STATE.stage = "4/4 · Đang chạy Policy Iteration (Evaluation + Improvement)..."
            STATE.vi_residuals = vi_curve
            STATE.summary.update({
                "vi_sweeps": int(vi_res.vi_sweeps or len(vi_hist)),
                "vi_time": round(float(vi_res.planning_time_seconds), 3),
                "vi_backups": int(vi_res.backup_count),
            })

        pi_res = policy_iteration(model, dp_cfg)
        pi_curve = [float(x) for x in pi_res.residual_history]
        total_time = round(time.perf_counter() - t0, 2)

        with STATE.lock:
            STATE.discretizer = discretizer
            STATE.vi_policy = vi_res.policy.copy()
            STATE.pi_policy = pi_res.policy.copy()
            STATE.pi_residuals = pi_curve
            STATE.summary.update({
                "pi_outer": int(pi_res.pi_outer_iterations or len(pi_curve)),
                "pi_inner": int(pi_res.pi_inner_sweeps or 0),
                "pi_time": round(float(pi_res.planning_time_seconds), 3),
                "pi_backups": int(pi_res.backup_count),
                "total_wall_time": total_time,
            })
            STATE.progress = 100
            STATE.status = "done"
            STATE.stage = f"Hoàn tất Training trong {total_time}s! Sẵn sàng chạy Live Inference."
    except Exception as exc:
        with STATE.lock:
            STATE.status = "error"
            STATE.error = str(exc)
            STATE.stage = f"Lỗi: {exc}"


def _run_inference(seed: int) -> dict[str, Any]:
    with STATE.lock:
        discretizer = STATE.discretizer
        vi_policy = STATE.vi_policy
        pi_policy = STATE.pi_policy
    if discretizer is None or vi_policy is None or pi_policy is None:
        raise RuntimeError("Chưa train model — hãy chạy Pha 1 (Training) trước.")

    env_cfg = EnvironmentConfig()

    def rollout_cp(policy_arr: np.ndarray | None, salt: int) -> dict[str, Any]:
        env = make_environment("CartPole-v1", env_cfg)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(salt + seed)
        frames = [
            {"t": 0, "x": round(float(obs[0]), 4), "theta": round(float(obs[2]), 4), "act": None, "ret": 0, "fb": False, "done": False}
        ]
        total = 0
        fb_count = 0
        for t in range(1, 501):
            if policy_arr is None:
                act = int(rng.integers(0, 2))
                fb = False
            else:
                s_idx = int(discretizer.encode_readonly(obs))
                act = int(policy_arr[s_idx])
                fb = act < 0
                if fb:
                    fb_count += 1
                    act = int(rng.integers(0, 2))
            obs, r, term, trunc, _ = env.step(act)
            total += int(r)
            frames.append({
                "t": t,
                "x": round(float(obs[0]), 4),
                "theta": round(float(obs[2]), 4),
                "act": act,
                "ret": total,
                "fb": fb,
                "done": bool(term or trunc),
            })
            if term or trunc:
                break
        env.close()
        return {"frames": frames, "return": total, "fallback_steps": fb_count}

    def rollout_mc() -> dict[str, Any]:
        env = make_environment("MountainCar-v0", env_cfg)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(9000 + seed)
        frames = [{"t": 0, "x": round(float(obs[0]), 4), "v": round(float(obs[1]), 4), "act": None, "ret": 0, "done": False}]
        total = 0
        for t in range(1, 201):
            act = int(rng.integers(0, 3))
            obs, r, term, trunc, _ = env.step(act)
            total += int(r)
            frames.append({"t": t, "x": round(float(obs[0]), 4), "v": round(float(obs[1]), 4), "act": act, "ret": total, "done": bool(term or trunc)})
            if term or trunc:
                break
        env.close()
        return {"frames": frames, "return": total}

    return {
        "seed": seed,
        "random": rollout_cp(None, 1000),
        "vi": rollout_cp(vi_policy, 2000),
        "pi": rollout_cp(pi_policy, 3000),
        "mountaincar": rollout_mc(),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Lab 1 · Live Training &amp; Inference Demo</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --blue:#38bdf8; --red:#f87171; --green:#4ade80; --amber:#fbbf24; }
  * { box-sizing:border-box; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--text); display:flex; justify-content:center; }
  .wrap { width:100%; max-width:1240px; }
  .eyebrow { font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--blue); font-weight:700; }
  h1 { margin:4px 0 6px; font-size:22px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:14px; }
  .section { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:16px; }
  .section h2 { margin:0 0 10px; font-size:16.5px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-bottom:12px; }
  button, select, input[type=number] { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:13px; font-weight:600; }
  button { cursor:pointer; }
  button.primary { background:#0284c7; border-color:#38bdf8; }
  button.green { background:#15803d; border-color:#4ade80; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .progress-wrap { height:10px; background:#0f172a; border-radius:999px; overflow:hidden; border:1px solid var(--border); margin:8px 0; }
  .progress-bar { height:100%; width:0%; background:linear-gradient(90deg,#0284c7,#38bdf8); transition:width .25s ease; }
  .stage { font-size:13px; color:#bae6fd; font-weight:600; margin-bottom:10px; }
  .kpis { display:grid; grid-template-columns:repeat(6,1fr); gap:8px; margin-bottom:12px; }
  @media (max-width:900px) { .kpis { grid-template-columns:repeat(3,1fr); } }
  .kpi { background:#0f172a; border:1px solid var(--border); border-radius:9px; padding:8px 10px; }
  .kpi .v { font-size:16px; font-weight:800; color:var(--blue); }
  .kpi .l { font-size:11px; color:var(--muted); margin-top:2px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .grid3 { display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; }
  @media (max-width:980px) { .grid2, .grid3 { grid-template-columns:1fr; } }
  canvas { width:100%; background:#0b1220; border-radius:10px; border:1px solid var(--border); display:block; }
  .mini-card { background:#0f172a; border:1px solid var(--border); border-radius:12px; padding:10px; }
  .mini-card h3 { margin:0 0 6px; font-size:14px; display:flex; justify-content:space-between; }
  .meta { font-size:12px; color:var(--muted); margin-top:6px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">Lab 01 · Real-Time Execution Server (Python + Gymnasium)</div>
  <h1>Demo chạy thực tế: Pha 1 Training (Sampling + VI/PI) → Pha 2 Inference trực tiếp</h1>
  <div class="sub">Chạy trực tiếp trên Python/Gymnasium thật ngay lúc thuyết trình — tự động phát chuyển động ngay sau khi chạy.</div>

  <div class="section">
    <h2>PHA 1 · LIVE TRAINING (Thu mẫu → Empirical MDP → Value Iteration &amp; Policy Iteration)</h2>
    <div class="row">
      <label style="font-size:13px;color:#94a3b8;">Ngân sách mẫu:</label>
      <select id="capSelect">
        <option value="20000">20,000 mẫu (siêu nhanh ~3s)</option>
        <option value="50000" selected>50,000 mẫu (nhanh ~6s)</option>
        <option value="100000">100,000 mẫu (~12s)</option>
        <option value="200000">200,000 mẫu (full như báo cáo ~25s)</option>
      </select>
      <button class="primary" id="trainBtn">▶ Bắt đầu Train thật</button>
    </div>
    <div class="progress-wrap"><div class="progress-bar" id="pBar"></div></div>
    <div class="stage" id="stageTxt">Chưa huấn luyện — bấm ▶ Bắt đầu Train thật để chạy trực tiếp.</div>
    <div class="kpis">
      <div class="kpi"><div class="v" id="kTrans">-</div><div class="l">Transitions đã thu</div></div>
      <div class="kpi"><div class="v" id="kStates">-</div><div class="l">Observed States</div></div>
      <div class="kpi"><div class="v" id="kPairs">-</div><div class="l">Known (s, a)</div></div>
      <div class="kpi"><div class="v" id="kEdges">-</div><div class="l">Successor Edges</div></div>
      <div class="kpi"><div class="v" id="kVi">-</div><div class="l">VI (sweeps · time)</div></div>
      <div class="kpi"><div class="v" id="kPi">-</div><div class="l">PI (outer / inner · time)</div></div>
    </div>
    <div class="grid2" style="margin-bottom:12px;">
      <div class="mini-card">
        <h3>Live Training Monitor · CartPole-v1 đang chạy thu mẫu <span id="monBadge" style="color:#fbbf24;">Chờ chạy</span></h3>
        <canvas id="cvTrainLive" width="560" height="200" style="height:200px;"></canvas>
      </div>
      <div class="mini-card">
        <h3>Bản đồ ô 10×10 sáng dần khi thu mẫu (Position × Angle) <span style="color:#94a3b8;font-size:12px;">log10(Visits)</span></h3>
        <canvas id="cvTrainGrid" width="560" height="200" style="height:200px;"></canvas>
      </div>
    </div>
    <div class="grid2">
      <div><canvas id="cvViConv" width="560" height="170" style="height:170px;"></canvas></div>
      <div><canvas id="cvPiConv" width="560" height="170" style="height:170px;"></canvas></div>
    </div>
  </div>

  <div class="section">
    <h2>PHA 2 · LIVE INFERENCE (Chạy thật env.step với Seed bất kỳ)</h2>
    <div class="row">
      <label style="font-size:13px;color:#94a3b8;">Seed bất kỳ:</label>
      <input type="number" id="seedInput" value="11" min="0" max="99999" style="width:100px;" />
      <button class="green" id="inferBtn" disabled>▶ Chạy Inference thật (Seed này)</button>
      <button id="pauseBtn" disabled>⏸ Tạm dừng</button>
      <label style="font-size:12.5px;color:#94a3b8;margin-left:auto;">Tốc độ:</label>
      <input type="range" id="fpsRange" min="10" max="60" step="5" value="30" />
      <span id="fpsTxt" style="font-size:12.5px;font-weight:700;">30 fps</span>
    </div>
    <div class="grid3">
      <div class="mini-card">
        <h3>CartPole · Random <span id="bRand" style="color:#f87171;">-</span></h3>
        <canvas id="cvRand" width="380" height="190" style="height:190px;"></canvas>
        <div class="meta"><span id="mRand">t=0</span><span id="mRandAng">θ=0.0°</span></div>
      </div>
      <div class="mini-card">
        <h3>CartPole · VI Policy <span id="bVi" style="color:#38bdf8;">-</span></h3>
        <canvas id="cvVi" width="380" height="190" style="height:190px;"></canvas>
        <div class="meta"><span id="mVi">t=0</span><span id="mViAng">θ=0.0°</span></div>
      </div>
      <div class="mini-card">
        <h3>CartPole · PI Policy <span id="bPi" style="color:#4ade80;">-</span></h3>
        <canvas id="cvPi" width="380" height="190" style="height:190px;"></canvas>
        <div class="meta"><span id="mPi">t=0</span><span id="mPiAng">θ=0.0°</span></div>
      </div>
    </div>
    <div class="mini-card" style="margin-top:12px;">
      <h3>MountainCar-v0 · Random Agent (200 bước) <span id="bMc" style="color:#fbbf24;">-</span></h3>
      <canvas id="cvMc" width="1140" height="165" style="height:165px;"></canvas>
      <div class="meta"><span id="mMc">t=0</span><span id="mMcPos">x=-0.50 · v=0.000 (Goal=0.50)</span></div>
    </div>
  </div>
</div>

<script>
let inferData = null, tick = 0, playing = true, lastTs = 0, pollTimer = null;

function drawLogCurve(canvas, values, title, color, xLabel, maxXVal, showMarkers) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 12px system-ui";
  ctx.fillText(title, 12, 16);
  if (!values || !values.length) {
    ctx.fillStyle = "#64748b"; ctx.font = "12px system-ui";
    ctx.fillText("Chờ dữ liệu hội tụ...", 12, 46);
    return;
  }
  const logs = values.map(v => Math.log10(Math.max(v, 1e-12)));
  const minY = Math.min(...logs), maxY = Math.max(...logs, minY + 1);
  const padL = 52, padR = 16, padT = 26, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  ctx.strokeStyle = "#334155"; ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Horizontal & vertical grid + X-axis ticks
  const xTotal = maxXVal || values.length;
  const nTicks = showMarkers ? Math.min(values.length, 10) : 5;
  ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui";
  for (let k = 0; k <= nTicks; k++) {
    const frac = nTicks > 0 ? k / nTicks : 0;
    const gx = padL + frac * plotW;
    ctx.strokeStyle = "rgba(148,163,184,0.14)";
    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke();
    const xVal = showMarkers ? Math.max(1, Math.round(1 + frac * (xTotal - 1))) : Math.round(frac * xTotal);
    ctx.fillText(String(xVal), gx - 8, H - 18);
  }
  // Y-axis ticks (log)
  ctx.fillText(`10^${maxY.toFixed(0)}`, 6, padT + 8);
  ctx.fillText(`10^${((maxY+minY)/2).toFixed(0)}`, 6, padT + plotH/2 + 4);
  ctx.fillText(`10^${minY.toFixed(0)}`, 6, padT + plotH);
  ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui";
  ctx.fillText(xLabel, padL + plotW/2 - 36, H - 4);

  // Curve
  ctx.strokeStyle = color; ctx.lineWidth = 2.2;
  ctx.beginPath();
  logs.forEach((lv, i) => {
    const px = padL + (i / Math.max(logs.length - 1, 1)) * plotW;
    const py = padT + (1 - (lv - minY) / (maxY - minY)) * plotH;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();
  if (showMarkers) {
    ctx.fillStyle = color;
    logs.forEach((lv, i) => {
      const px = padL + (i / Math.max(logs.length - 1, 1)) * plotW;
      const py = padT + (1 - (lv - minY) / (maxY - minY)) * plotH;
      ctx.beginPath(); ctx.arc(px, py, 3.6, 0, Math.PI * 2); ctx.fill();
    });
  }
}

function drawCartPole(canvas, f, accent) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!f) return;
  const trackY = H * 0.78;
  const xToPx = x => W/2 + (x / 2.6) * (W * 0.44);

  // Danger borders +-2.4m
  ctx.strokeStyle = "rgba(248,113,113,0.45)";
  ctx.setLineDash([4, 4]);
  for (const bx of [-2.4, 2.4]) {
    const px = xToPx(bx);
    ctx.beginPath(); ctx.moveTo(px, 14); ctx.lineTo(px, trackY + 14); ctx.stroke();
  }
  ctx.setLineDash([]);

  ctx.strokeStyle = "#475569"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(14, trackY); ctx.lineTo(W - 14, trackY); ctx.stroke();
  ctx.fillStyle = "#64748b"; ctx.font = "10px system-ui";
  ctx.fillText("-2.4m", xToPx(-2.4) - 12, trackY + 24);
  ctx.fillText("0m", xToPx(0) - 7, trackY + 24);
  ctx.fillText("+2.4m", xToPx(2.4) - 14, trackY + 24);

  const cx = xToPx(f.x);
  ctx.fillStyle = f.fb ? "#f59e0b" : accent;
  ctx.fillRect(cx - 22, trackY - 18, 44, 18);
  const poleLen = 84;
  const px2 = cx + Math.sin(f.theta) * poleLen;
  const py2 = (trackY - 18) - Math.cos(f.theta) * poleLen;
  ctx.strokeStyle = f.done && Math.abs(f.theta) > 0.209 ? "#ef4444" : "#f8fafc";
  ctx.lineWidth = 6; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(cx, trackY - 18); ctx.lineTo(px2, py2); ctx.stroke();
  if (f.act !== null && f.act !== undefined) {
    ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 11px system-ui";
    ctx.fillText(f.act === 1 ? "Action: Phải →" : "Action: ← Trái", 10, 16);
  }
  if (f.fb) {
    ctx.fillStyle = "#fbbf24"; ctx.font = "bold 11px system-ui";
    ctx.fillText("⚠ FALLBACK", 10, 32);
  }
}

function drawMountainCar(canvas, f) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!f) return;
  const xToPx = x => ((x - (-1.25)) / (0.65 - (-1.25))) * (W - 60) + 30;
  const yOf = x => Math.sin(3 * x) * 0.45 + 0.55;
  const yToPx = y => H - 24 - y * (H - 46);

  ctx.strokeStyle = "#64748b"; ctx.lineWidth = 3;
  ctx.beginPath();
  for (let i = 0; i <= 180; i++) {
    const x = -1.2 + (1.8 * i / 180);
    const px = xToPx(x), py = yToPx(yOf(x));
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();

  const gx = xToPx(0.5), gy = yToPx(yOf(0.5));
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(gx, gy - 28); ctx.stroke();
  ctx.fillStyle = "#ef4444";
  ctx.beginPath(); ctx.moveTo(gx, gy - 28); ctx.lineTo(gx + 18, gy - 21); ctx.lineTo(gx, gy - 14); ctx.closePath(); ctx.fill();

  const cx = xToPx(f.x), cy = yToPx(yOf(f.x));
  const ang = -Math.atan(Math.cos(3 * f.x) * 1.35 * 0.35);
  ctx.save(); ctx.translate(cx, cy - 9); ctx.rotate(ang);
  ctx.fillStyle = "#f59e0b"; ctx.fillRect(-16, -9, 32, 13);
  ctx.fillStyle = "#e2e8f0";
  ctx.beginPath(); ctx.arc(-9, 5, 4.5, 0, Math.PI*2); ctx.arc(9, 5, 4.5, 0, Math.PI*2); ctx.fill();
  ctx.restore();
}

function drawVisitGrid(canvas, grid) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!grid || !grid.length) return;
  const rows = grid.length, cols = grid[0].length;
  let maxLog = 0.01;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    if (grid[r][c] > 0) maxLog = Math.max(maxLog, Math.log10(grid[r][c] + 1));
  }
  const padL = 44, padR = 12, padT = 10, padB = 22;
  const cw = (W - padL - padR) / cols, ch = (H - padT - padB) / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = grid[rows - 1 - r][c];
      const x = padL + c * cw, y = padT + r * ch;
      if (v <= 0) {
        ctx.fillStyle = "#1e293b";
      } else {
        const t = Math.min(1, Math.log10(v + 1) / maxLog);
        const R = Math.round(56 + 199 * t), G = Math.round(189 - 100 * t), B = Math.round(248 - 200 * t);
        ctx.fillStyle = `rgb(${R},${G},${B})`;
      }
      ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
    }
  }
  ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui";
  ctx.fillText("+12°", 6, padT + 10);
  ctx.fillText("  0°", 6, padT + (H - padT - padB)/2 + 4);
  ctx.fillText("-12°", 6, H - padB - 2);
  ctx.fillText("-2.4m", padL, H - 6);
  ctx.fillText("Cart Position x (0m)", padL + (W - padL - padR)/2 - 52, H - 6);
  ctx.fillText("+2.4m", W - padR - 32, H - 6);
}

async function pollTrain() {
  const r = await fetch("/api/train/status");
  const d = await r.json();
  document.getElementById("pBar").style.width = `${d.progress}%`;
  document.getElementById("stageTxt").textContent = d.stage;
  if (d.live_frame) {
    drawCartPole(document.getElementById("cvTrainLive"), d.live_frame, "#f59e0b");
    document.getElementById("monBadge").textContent = `Ep #${d.live_frame.ep} · t=${d.live_frame.t} · θ=${(d.live_frame.theta*180/Math.PI).toFixed(1)}°`;
  }
  if (d.grid_visits) {
    drawVisitGrid(document.getElementById("cvTrainGrid"), d.grid_visits);
  }
  const s = d.summary || {};
  if (s.total_transitions) document.getElementById("kTrans").textContent = s.total_transitions.toLocaleString();
  if (s.observed_states) document.getElementById("kStates").textContent = `${s.observed_states} (${(100-s.unsupported_pct).toFixed(1)}%)`;
  if (s.known_pairs) document.getElementById("kPairs").textContent = s.known_pairs.toLocaleString();
  if (s.successor_edges) document.getElementById("kEdges").textContent = s.successor_edges.toLocaleString();
  if (s.vi_sweeps) document.getElementById("kVi").textContent = `${s.vi_sweeps} · ${s.vi_time}s`;
  if (s.pi_outer) document.getElementById("kPi").textContent = `${s.pi_outer}/${s.pi_inner} · ${s.pi_time}s`;
  drawLogCurve(document.getElementById("cvViConv"), d.vi_residuals, "VI Residual (log) vs Bellman Sweeps", "#38bdf8", "Bellman Sweep", s.vi_sweeps, false);
  drawLogCurve(document.getElementById("cvPiConv"), d.pi_residuals, "PI Residual (log) vs Outer Iterations", "#f87171", "Outer Iteration", s.pi_outer, true);
  if (d.status === "done") {
    clearInterval(pollTimer); pollTimer = null;
    document.getElementById("trainBtn").disabled = false;
    document.getElementById("inferBtn").disabled = false;
    runInference(); // auto-run live inference right after training!
  } else if (d.status === "error") {
    clearInterval(pollTimer); pollTimer = null;
    document.getElementById("trainBtn").disabled = false;
  }
}

async function startTrain() {
  document.getElementById("trainBtn").disabled = true;
  document.getElementById("inferBtn").disabled = true;
  ["kTrans","kStates","kPairs","kEdges","kVi","kPi"].forEach(id => { document.getElementById(id).textContent = "-"; });
  const cap = Number(document.getElementById("capSelect").value);
  await fetch("/api/train", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({sample_cap: cap}) });
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(pollTrain, 65);
  pollTrain();
}

async function runInference() {
  const seed = Number(document.getElementById("seedInput").value) || 0;
  document.getElementById("inferBtn").disabled = true;
  const r = await fetch("/api/inference", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({seed}) });
  inferData = await r.json();
  document.getElementById("inferBtn").disabled = false;
  document.getElementById("pauseBtn").disabled = false;
  tick = 0; playing = true;
  document.getElementById("pauseBtn").textContent = "⏸ Tạm dừng";
}

function animate(ts) {
  const fps = Number(document.getElementById("fpsRange").value);
  if (inferData && playing && ts - lastTs >= 1000 / fps) {
    lastTs = ts;
    const maxLen = Math.max(inferData.random.frames.length, inferData.vi.frames.length, inferData.pi.frames.length, inferData.mountaincar.frames.length);
    tick = (tick + 1) % (maxLen + 30);
    const rf = inferData.random.frames[Math.min(tick, inferData.random.frames.length - 1)];
    const vf = inferData.vi.frames[Math.min(tick, inferData.vi.frames.length - 1)];
    const pf = inferData.pi.frames[Math.min(tick, inferData.pi.frames.length - 1)];
    const mf = inferData.mountaincar.frames[Math.min(tick, inferData.mountaincar.frames.length - 1)];
    drawCartPole(document.getElementById("cvRand"), rf, "#ef4444");
    drawCartPole(document.getElementById("cvVi"), vf, "#2563eb");
    drawCartPole(document.getElementById("cvPi"), pf, "#16a34a");
    drawMountainCar(document.getElementById("cvMc"), mf);
    document.getElementById("bRand").textContent = `Ret=${inferData.random.return}`;
    document.getElementById("bVi").textContent = `Ret=${inferData.vi.return} (FB=${inferData.vi.fallback_steps})`;
    document.getElementById("bPi").textContent = `Ret=${inferData.pi.return} (FB=${inferData.pi.fallback_steps})`;
    document.getElementById("bMc").textContent = `Ret=${inferData.mountaincar.return}`;
    document.getElementById("mRand").textContent = `t=${rf.t}/${inferData.random.return}`;
    document.getElementById("mRandAng").textContent = `θ=${(rf.theta*180/Math.PI).toFixed(1)}°`;
    document.getElementById("mVi").textContent = `t=${vf.t}/${inferData.vi.return}`;
    document.getElementById("mViAng").textContent = `θ=${(vf.theta*180/Math.PI).toFixed(1)}°`;
    document.getElementById("mPi").textContent = `t=${pf.t}/${inferData.pi.return}`;
    document.getElementById("mPiAng").textContent = `θ=${(pf.theta*180/Math.PI).toFixed(1)}°`;
    document.getElementById("mMc").textContent = `t=${mf.t}/${inferData.mountaincar.frames.length-1}`;
    document.getElementById("mMcPos").textContent = `x=${mf.x.toFixed(2)} · v=${mf.v.toFixed(3)} (Goal=0.50)`;
  }
  requestAnimationFrame(animate);
}

document.getElementById("trainBtn").onclick = startTrain;
document.getElementById("inferBtn").onclick = runInference;
document.getElementById("pauseBtn").onclick = () => {
  playing = !playing;
  document.getElementById("pauseBtn").textContent = playing ? "⏸ Tạm dừng" : "▶ Tiếp tục";
};
document.getElementById("fpsRange").oninput = e => { document.getElementById("fpsTxt").textContent = `${e.target.value} fps`; };

drawLogCurve(document.getElementById("cvViConv"), [], "VI Residual (log) vs Bellman Sweeps", "#38bdf8", "Sweeps");
drawLogCurve(document.getElementById("cvPiConv"), [], "PI Residual (log) vs Outer Iterations", "#f87171", "Outer Iters");
requestAnimationFrame(animate);
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/train/status":
            with STATE.lock:
                self._send_json(200, {
                    "status": STATE.status,
                    "stage": STATE.stage,
                    "progress": STATE.progress,
                    "error": STATE.error,
                    "summary": STATE.summary,
                    "vi_residuals": STATE.vi_residuals,
                    "pi_residuals": STATE.pi_residuals,
                    "live_frame": STATE.live_frame,
                    "grid_visits": STATE.grid_visits,
                })
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if self.path == "/api/train":
            cap = int(data.get("sample_cap", 50_000))
            cap = max(5_000, min(200_000, cap))
            with STATE.lock:
                if STATE.status == "running":
                    self._send_json(409, {"error": "Training already in progress"})
                    return
            threading.Thread(target=_run_training_job, args=(cap,), daemon=True).start()
            self._send_json(202, {"started": True, "sample_cap": cap})
        elif self.path == "/api/inference":
            seed = int(data.get("seed", 11))
            try:
                res = _run_inference(seed)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
        else:
            self._send_json(404, {"error": "Not found"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1 Live Training & Inference Web Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Lab 1 Live Server running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
