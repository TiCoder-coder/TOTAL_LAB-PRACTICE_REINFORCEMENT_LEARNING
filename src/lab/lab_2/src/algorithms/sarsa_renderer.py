"""HTML renderers for N08 (SARSA Theory) and N09 (SARSA Training & C02)."""

from __future__ import annotations

import base64
from html import escape
import io
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..contracts import UpdateTrace
from ..html_visualize.renderers import table
from ..html_visualize.theme import STYLE

_MAP_4X4 = ("SFFF", "FHFH", "FFFH", "HFFG")
_ARROWS = ("←", "↓", "→", "↑")


def _esc(value: object) -> str:
    return escape(str(value), quote=True)


def _metrics(items: tuple[tuple[object, str], ...]) -> str:
    return (
        '<div class="metrics">'
        + "".join(
            f'<div class="metric"><strong>{_esc(val)}</strong><span>{_esc(label)}</span></div>'
            for val, label in items
        )
        + "</div>"
    )


def render_sarsa_update(trace_explore: UpdateTrace, trace_greedy: UpdateTrace) -> str:
    """Render N08 fixture V04 comparing exploratory and greedy next_action with V03."""
    rows = [
        (
            "V04 · SARSA (a'=1 khám phá)",
            trace_explore.next_action,
            f"{trace_explore.old_q:.2f}",
            f"{trace_explore.bootstrap_value:.2f}",
            f"{trace_explore.target:.2f}",
            f"{trace_explore.td_error:+.2f}",
            f"{trace_explore.new_q:.2f}",
        ),
        (
            "V04 · SARSA (a'=2 cực đại)",
            trace_greedy.next_action,
            f"{trace_greedy.old_q:.2f}",
            f"{trace_greedy.bootstrap_value:.2f}",
            f"{trace_greedy.target:.2f}",
            f"{trace_greedy.td_error:+.2f}",
            f"{trace_greedy.new_q:.2f}",
        ),
        ("V03 · Q-learning (max hàng s')", "max (2)", "0.20", "0.80", "0.72", "+0.52", "0.46"),
    ]
    body = (
        table(
            "Kiểm chứng số học một bước (V04 vs V03)",
            ("Trường hợp", "a'", "Q cũ", "Bootstrap", "Target Y", "TD error δ", "Q mới"),
            rows,
        )
        + '<aside class="note"><strong>Nhận xét V04</strong><br>'
        "Khi a′ = 2 trùng cực đại, SARSA cho đúng Q mới = 0.46 như Q-learning. "
        "Khi behavior policy chọn action khám phá a′ = 1 (Q = 0.2 &lt; 0.8), target SARSA hạ xuống 0.18 "
        "làm Q mới giảm về 0.19 — phản ánh trực tiếp chi phí khám phá của policy đang chạy.</aside>"
    )
    return (
        STYLE
        + '<section class="rl2" aria-label="N08 SARSA Theory">'
        + '<header class="hero"><div class="eyebrow">Lab 02 / N08 / Lạc</div>'
        + "<h2>SARSA Theory · Fixture V04</h2>"
        + "<p>Đối chiếu phép cập nhật on-policy SARSA (Y = r + γ Q[s′, a′]) trên hai bản Q độc lập với cùng transition V03.</p></header>"
        + body
        + "</section>"
    )


def render_sarsa_instructions(run_path: Path | None) -> str:
    """Render fallback instructions when a SARSA demo run directory is missing."""
    missing = _esc(run_path) if run_path is not None else "chưa chọn"
    body = (
        f'<aside class="note"><strong>Chưa tìm thấy artifact SARSA</strong><br>'
        f"Đường dẫn hiện tại: <code>{missing}</code>.<br>"
        "Chạy lệnh sau tại thư mục gốc repo để tạo run 20.000 episode mới:<br>"
        "<code>python -m src.lab.lab_2.src.algorithms.run_sarsa_demo</code></aside>"
    )
    return (
        STYLE
        + '<section class="rl2" aria-label="N09 SARSA Demo Missing">'
        + '<header class="hero"><div class="eyebrow">Lab 02 / N09 / Lạc</div>'
        + "<h2>SARSA Training &amp; On-policy Artifact</h2></header>"
        + body
        + "</section>"
    )


def _learning_curve_img_html(
    history: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    window: int,
) -> str:
    """Render a compact 2-panel SARSA training curve (rolling goal rate + epsilon/delta Q) as base64 PNG."""
    episodes = np.arange(1, len(history) + 1, dtype=np.int64)
    goals = np.array([1.0 if row["outcome"] == "goal" else 0.0 for row in history], dtype=np.float64)
    epsilons = np.array([float(row["epsilon_used"]) for row in history], dtype=np.float64)
    csum = np.cumsum(np.insert(goals, 0, 0.0))
    win = max(1, min(window, len(history)))
    rolling = np.empty_like(goals)
    for i in range(len(goals)):
        start = max(0, i + 1 - win)
        rolling[i] = (csum[i + 1] - csum[start]) / (i + 1 - start)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.6))
    ax1.plot(episodes, rolling, color="#0284c7", linewidth=1.8, label=f"Rolling goal rate ({win} ep)")
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_xlabel("Training episode")
    ax1.set_ylabel("Goal rate")
    ax1.set_title("SARSA Training Learning Curve (Rolling Goal Rate)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    ax2.plot(episodes, epsilons, color="#d97706", linewidth=1.8, label="Epsilon (ε)")
    ax2.set_xlabel("Training episode")
    ax2.set_ylabel("Epsilon", color="#b45309")
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Exploration Decay (ε) & Q-table Change (max |ΔQ|)")
    ax2_r = ax2.twinx()
    diag_eps = [int(d["episode"]) for d in diagnostics]
    diag_dq = [float(d["max_abs_delta"]) for d in diagnostics]
    ax2_r.plot(diag_eps, diag_dq, "o-", color="#7c3aed", markersize=4, linewidth=1.5, label="max |ΔQ|")
    ax2_r.set_ylabel("max |ΔQ|", color="#6d28d9")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f'<div style="margin:12px 0;text-align:center;">'
        f'<img src="data:image/png;base64,{encoded}" alt="SARSA Training Learning Curve" '
        f'style="max-width:100%;height:auto;border-radius:10px;border:1px solid #cbd5e1;" /></div>'
    )


def _policy_grid_html(q_table: np.ndarray, map_rows: tuple[str, ...] = _MAP_4X4) -> str:
    width = len(map_rows[0])
    kinds = {"S": "start", "F": "frozen", "H": "hole", "G": "goal"}
    tiles = []
    for r, row in enumerate(map_rows):
        for c, tile in enumerate(row):
            s = r * width + c
            best_val = float(np.max(q_table[s]))
            best_acts = np.flatnonzero(q_table[s] == best_val)
            arrow = "☠" if tile == "H" else ("🏁" if tile == "G" else "".join(_ARROWS[int(a)] for a in best_acts))
            sub = "Goal (+1)" if tile == "G" else ("Hole (0)" if tile == "H" else f"maxQ={best_val:.3f}")
            tiles.append(
                f'<div class="tile {kinds[tile]}" title="State {s}">'
                f"<strong>{tile} · {arrow}</strong><small>s={s} · {sub}</small></div>"
            )
    return f'<div class="map" style="grid-template-columns:repeat({width},1fr)">' + "".join(tiles) + "</div>"


def render_sarsa_training(
    manifest: dict[str, Any],
    history: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    q_table: np.ndarray,
    trace_pair: list[dict[str, Any]],
) -> str:
    """Render N09 SARSA demo artifact: KPIs, 4x4 policy map, 2-step trace, diagnostics, Q-table."""
    outcomes = [row["outcome"] for row in history]
    n_goal = outcomes.count("goal")
    n_hole = outcomes.count("hole")
    n_timeout = outcomes.count("timeout")
    window = int(manifest["config"]["window"])
    first_win = history[:window]
    last_win = history[-window:]
    first_rate = sum(1 for r in first_win if r["outcome"] == "goal") / max(len(first_win), 1)
    last_rate = sum(1 for r in last_win if r["outcome"] == "goal") / max(len(last_win), 1)
    rk = manifest["run_key"]
    seeds = manifest["seeds"]
    last_diag = diagnostics[-1]

    kpis = _metrics((
        (f"{len(history):,}", "Training episodes"),
        (f"{n_goal:,}", "Tổng lượt tới đích G"),
        (f"{last_rate:.3f}", f"Goal rate {window} ep cuối"),
        (f"{last_diag['distinct_pairs']} / {q_table.size}", "Cặp (s, a) đã thăm"),
    ))
    meta_rows = [
        ("RunKey", f"{rk['algorithm']} | decay={rk['decay_id']} | seed={rk['base_seed']}"),
        ("train_env_seed / train_policy_seed", f"{seeds['train_env_seed']} / {seeds['train_policy_seed']}"),
        ("Outcomes (goal / hole / timeout)", f"{n_goal:,} / {n_hole:,} / {n_timeout:,}"),
        (f"Training goal rate ({window} ep đầu → cuối)", f"{first_rate:.3f} → {last_rate:.3f}"),
        ("Best checkpoint (rolling training goal rate)", f"ep {manifest['best_episode']:,} ({manifest['best_rolling_goal_rate']:.3f})"),
        ("Schema & Checksum", f"{manifest['schema_version']} · PASS"),
    ]
    trace_rows = [
        (
            f"Step {i}",
            tr["transition"]["state"],
            tr["transition"]["action"],
            f"{tr['transition']['reward']:.1f}",
            tr["transition"]["next_state"],
            tr["next_action"],
            f"{tr['target']:.4f}",
            f"{tr['new_q']:.4f}",
        )
        for i, tr in enumerate(trace_pair, 1)
    ]
    diag_rows = [
        (d["episode"], f"{d['max_abs_delta']:.6f}", f"{d['total_visits']:,}", d["distinct_pairs"])
        for d in diagnostics
    ]
    q_rows = [
        (s, *(f"{v:.4f}" for v in q_table[s]), _ARROWS[int(np.argmax(q_table[s]))])
        for s in range(q_table.shape[0])
    ]

    content = (
        kpis
        + "<h3>Thông tin lượt chạy SARSA (D09)</h3>"
        + table("Cấu hình & kết quả từ artifact", ("Chỉ số", "Giá trị"), meta_rows)
        + "<h3>Learning Curve huấn luyện SARSA (20.000 episode)</h3>"
        + _learning_curve_img_html(history, diagnostics, window)
        + "<h3>Bản đồ policy SARSA trên lưới 4×4 (S / F / H / G)</h3>"
        + _policy_grid_html(q_table)
        + "<h3>Trace 2 bước thật chứng minh tái sử dụng a′ (T04.4 &amp; C02)</h3>"
        + table(
            "a′ ở Step 1 trùng khớp chính xác action thực thi ở Step 2",
            ("Bước", "s", "a", "r", "s'", "a'", "Target Y", "Q mới"),
            trace_rows,
        )
        + '<details><summary>Xem chẩn đoán Q-table theo mốc (20 mốc D08)</summary>'
        + table("QDiagnostic theo mốc", ("Episode", "max |ΔQ|", "Tổng visits", "Cặp (s,a)"), diag_rows)
        + "</details>"
        + '<details><summary>Xem Q-table cuối cùng (16 × 4)</summary>'
        + table("Q-table SARSA sau huấn luyện", ("State", "Left (0)", "Down (1)", "Right (2)", "Up (3)", "Argmax"), q_rows)
        + "</details>"
        + '<aside class="note"><strong>C02 &amp; Giới hạn diễn giải</strong><br>'
        "SARSA cập nhật on-policy bằng Q(s′, a′) của hành động sắp thực thi nên phản ánh trực tiếp rủi ro khám phá khi ε &gt; 0. "
        "Run này là demo 1 seed (20.000 episode); đánh giá greedy nhiều seed và so sánh thống kê Q-learning vs SARSA thuộc N13 (M05).</aside>"
    )
    return (
        STYLE
        + '<section class="rl2" aria-label="N09 SARSA Training">'
        + '<header class="hero"><div class="eyebrow">Lab 02 / N09 / Lạc</div>'
        + "<h2>SARSA Training, Artifact &amp; C02 Analysis</h2>"
        + "<p>Đọc artifact đã kiểm chứng từ run demo SARSA 20.000 episode (decay 0.999, seed 0) trên FrozenLake-v1 4×4 slippery.</p></header>"
        + content
        + "</section>"
    )
