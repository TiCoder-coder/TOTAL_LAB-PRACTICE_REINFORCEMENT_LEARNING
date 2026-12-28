"""HTML presentation for the Viên-owned Q-learning notebook sections."""

from __future__ import annotations

from html import escape

import numpy as np

from ..contracts import UpdateTrace
from ..html_visualize.renderers import table
from ..html_visualize.theme import STYLE


def _text(value: object) -> str:
    return escape(str(value), quote=True)


def _panel(section: str, title: str, description: str, content: str) -> str:
    return (
        STYLE
        + f'<section class="rl2" aria-label="{_text(title)}">'
        + f'<header class="hero"><div class="eyebrow">Lab 02 / {_text(section)} / Viên</div>'
        + f'<h2>{_text(title)}</h2><p>{_text(description)}</p></header>{content}</section>'
    )


def _metrics(items: tuple[tuple[object, str], ...]) -> str:
    cards = "".join(
        f'<div class="metric"><strong>{_text(value)}</strong><span>{_text(label)}</span></div>'
        for value, label in items
    )
    return f'<div class="metrics">{cards}</div>'


def render_q_update(trace: UpdateTrace) -> str:
    """Render the one-step Q-learning calculation used as fixture V03."""
    if not isinstance(trace, UpdateTrace):
        raise TypeError("trace must be UpdateTrace")
    transition = trace.transition
    content = _metrics(
        ((f"{trace.target:.3f}", "Target Y"), (f"{trace.td_error:.3f}", "TD error δ"), (f"{trace.new_q:.3f}", "Q mới"))
    )
    content += "<h3>Trace cập nhật một transition</h3>" + table(
        "V03 · phép tính minh họa, không phải kết quả huấn luyện",
        ("Đại lượng", "Giá trị"),
        (
            ("State, action, next state", f"{transition.state}, {transition.action}, {transition.next_state}"),
            ("Reward", transition.reward),
            ("Old Q(s,a)", trace.old_q),
            ("max Q(s′, ·)", trace.bootstrap_value),
            ("Target Y", trace.target),
            ("TD error δ", trace.td_error),
            ("New Q(s,a)", trace.new_q),
        ),
    )
    content += (
        '<aside class="note"><strong>Off-policy</strong><br>'
        "Action được chọn để tương tác có thể khác action tốt nhất ở state kế tiếp. "
        "Target Q-learning vẫn dùng max Q tại state thực tế vừa quan sát.</aside>"
    )
    return _panel("N06", "Q-learning Theory", "Từ transition đến một lần cập nhật Q.", content)


def render_training_result(
    manifest: dict,
    history: list[dict],
    diagnostics: list[dict],
    q_table: np.ndarray,
    demo_trace: dict | None = None,
) -> str:
    """Render a completed M03 run without changing or persisting its data."""
    if not isinstance(manifest, dict) or not history or not diagnostics:
        raise ValueError("manifest, history, and diagnostics must describe a completed run")
    if not isinstance(q_table, np.ndarray) or q_table.ndim != 2:
        raise ValueError("q_table must be a matrix")

    config = manifest["config"]
    seeds = manifest["seeds"]
    key = manifest["run_key"]
    environment = manifest["environment"]
    map_rows = environment["map_rows"]
    decision_tiles = {"S", "F"}
    decision_state_ids = [
        row_index * len(map_rows[0]) + col_index
        for row_index, row in enumerate(map_rows)
        for col_index, tile in enumerate(row)
        if tile in decision_tiles
    ]
    goals = sum(row["outcome"] == "goal" for row in history)
    holes = sum(row["outcome"] == "hole" for row in history)
    timeouts = sum(row["outcome"] == "timeout" for row in history)
    window = config["window"]
    first_rate = sum(row["outcome"] == "goal" for row in history[:window]) / window
    last_rate = sum(row["outcome"] == "goal" for row in history[-window:]) / window
    final_visits = np.asarray(diagnostics[-1]["visits"], dtype=np.int64)
    # Restrict the coverage denominator to nonterminal tiles reachable from S.
    width = len(map_rows[0])
    start = ''.join(map_rows).index('S')
    reachable = {start}
    frontier = [start]
    while frontier:
        state = frontier.pop()
        row, col = divmod(state, width)
        for nr, nc in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
            neighbour = nr*width+nc
            if 0<=nr<len(map_rows) and 0<=nc<width and map_rows[nr][nc] in decision_tiles and neighbour not in reachable:
                reachable.add(neighbour); frontier.append(neighbour)
    decision_state_ids = [state for state in decision_state_ids if state in reachable]
    visited_state_ids = [state for state in decision_state_ids if np.any(final_visits[state] > 0)]
    total_steps = int(final_visits.sum())
    visited_pairs = int(np.count_nonzero(final_visits))

    cards = _metrics(
        (
            (len(history), "Episode hoàn tất"),
            (goals, "Goal"),
            (holes, "Hole"),
            (timeouts, "Timeout"),
            (f"{last_rate:.1%}", f"Goal rate · {window} episode cuối"),
            (f"{visited_pairs}/{len(decision_state_ids) * q_table.shape[1]}", "Cặp state–action đã thăm"),
            (f"{len(visited_state_ids)}/{len(decision_state_ids)}", "State quyết định đã thăm"),
            (total_steps, "Tổng bước train"),
        )
    )
    config_rows = (
        ("Run ID", manifest["run_id"]),
        ("Algorithm / decay", f'{key["algorithm"]} / {key["decay_id"]}'),
        ("Base seed", seeds["base_seed"]),
        ("Training environment seed", seeds["train_env_seed"]),
        ("Training policy seed", seeds["train_policy_seed"]),
        ("Môi trường", f'{environment["env_id"]} · {len(map_rows)}×{len(map_rows[0])} · slippery={environment["is_slippery"]}'),
        ("α / γ", f'{config["alpha"]} / {config["gamma"]}'),
        ("Horizon / bootstrap timeout", f'{environment["effective_horizon"]} / {config["bootstrap_on_timeout"]}'),
        ("ε đầu / sàn", f'{config["epsilon_start"]} / {config["epsilon_floor"]}'),
        ("Runtime", f'{manifest["runtime"]["python"]} · Gymnasium {manifest["runtime"]["gymnasium"]} · NumPy {manifest["runtime"]["numpy"]}'),
        ("Tỉ lệ goal đầu/cuối cửa sổ", f"{first_rate:.1%} / {last_rate:.1%}"),
    )
    content = cards + "<h3>Cấu hình và lần chạy</h3>" + table(
        "Một run demo · một base seed", ("Mục", "Giá trị"), config_rows
    )
    labels = environment["action_labels"]
    content += "<h3>Q-table cuối</h3>" + table(
        "Giá trị Q theo state và action",
        ("State", *labels),
        [(state, *(f"{value:.4f}" for value in row)) for state, row in enumerate(q_table)],
    )
    diagnostic_rows = []
    previous_visits = np.zeros_like(final_visits)
    previous_q = np.zeros_like(q_table)
    previous_episode = 0
    previous_goals = 0
    final_intervals = []
    for point in diagnostics:
        episode = point["episode"]
        goals_to_date = sum(row["outcome"] == "goal" for row in history[:episode])
        current_visits = np.asarray(point["visits"], dtype=np.int64)
        current_q = np.asarray(point["q_snapshot"], dtype=np.float64)
        interval_visits = current_visits - previous_visits
        changed_argmax_states = sum(
            bool(np.any(previous_visits[state] > 0) and np.any(current_visits[state] > 0)
                 and not np.array_equal(np.flatnonzero(previous_q[state] == np.max(previous_q[state])),
                                        np.flatnonzero(current_q[state] == np.max(current_q[state]))))
            for state in decision_state_ids
        )
        diagnostic_rows.append((
            f'{previous_episode+1}–{episode}', f'{point["max_abs_delta"]:.6f}',
            int(np.count_nonzero(interval_visits)), int(np.count_nonzero(current_visits)),
            int(interval_visits.sum()), changed_argmax_states, goals_to_date-previous_goals,
        ))
        final_intervals.append((f'{previous_episode+1}–{episode}', point['max_abs_delta'], goals_to_date-previous_goals))
        previous_goals = goals_to_date
        previous_visits = current_visits
        previous_q = current_q
        previous_episode = episode
    content += "<h3>Diagnostics theo mốc</h3>" + table(
        "K10/K11 · toàn kỳ, gồm ba khoảng cuối",
        ("Khoảng", "Max |ΔQ|", "Cặp được cập nhật trong khoảng", "Cặp tích lũy", "Steps trong khoảng", "State đổi argmax", "Goal trong khoảng"),
        diagnostic_rows,
    )
    arrows = {0: "←", 1: "↓", 2: "→", 3: "↑"}
    action_labels = environment["action_labels"]
    tiles = []
    for row_index, map_row in enumerate(map_rows):
        for col_index, tile in enumerate(map_row):
            state = row_index * len(map_row) + col_index
            if tile in decision_tiles:
                if state in visited_state_ids:
                    best = np.flatnonzero(q_table[state] == np.max(q_table[state]))
                    directions = " ".join(f'{arrows.get(int(action), action)} {action_labels[int(action)]}' for action in best)
                    classes, label = "tile start" if tile == "S" else "tile frozen", directions
                else:
                    classes, label = "tile unvisited", "Chưa thăm"
            else:
                classes = "tile goal" if tile == "G" else "tile hole"
                label = "Đích" if tile == "G" else "Hố"
            tiles.append(
                f'<div class="{classes}" title="State {state} · visits {int(final_visits[state].sum())}">'
                f'<strong>{_text(tile)}</strong><small>s = {state}</small><span>{_text(label)}</span></div>'
            )
    content += "<h3>Hướng greedy theo Q cuối</h3>" + (
        '<style>.rl2 .policy-map .tile{min-height:90px;aspect-ratio:unset;padding:8px;text-align:center}'
        '.rl2 .policy-map .tile span{font-size:11px;font-weight:650}.rl2 .policy-map .tile.unvisited{opacity:.62}'
        '</style>'
        + f'<div class="map policy-map" style="grid-template-columns:repeat({len(map_rows[0])},1fr)">'
        + "".join(tiles) + "</div>"
    )
    content += (
        '<aside class="note"><strong>Đọc K10/K11</strong><br>'
        f'Đã thăm {len(visited_state_ids)}/{len(decision_state_ids)} state có thể quyết định và '
        f'{visited_pairs}/{len(decision_state_ids) * q_table.shape[1]} cặp state–action; '
        f'tổng visits {total_steps}; tổng bước history {sum(row["steps"] for row in history)}. Các state terminal không được tính vào mẫu số độ phủ.'
        '</aside>'
    )
    last_three = '; '.join(f'{interval}: ΔQ={delta:.3f}, {goals} goal' for interval,delta,goals in final_intervals[-3:])
    content += '<aside class="note"><strong>Nhận xét các khoảng cuối</strong><br>' + _text(last_three) + (
        '. Với learning rate cố định và môi trường trượt, Q có thể tiếp tục dao động. '
        'Độ phủ đầy đủ và tỉ lệ thắng tăng chưa chứng minh Q hội tụ hoặc policy tối ưu.</aside>'
    )
    content += "<h3>Tỉ lệ goal theo cửa sổ</h3>" + table(
        f"Cửa sổ trượt · W = {window}",
        ("Khoảng episode", "Goal rate"),
        ((f"1–{window}", f"{first_rate:.1%}"), (f"{len(history)-window+1}–{len(history)}", f"{last_rate:.1%}")),
    )
    content += '<aside class="note">Hai cửa sổ training có chênh lệch ' + _text(f'{100*(last_rate-first_rate):+.1f}') + (
        ' điểm phần trăm. Đây là hành vi ε-greedy khi học; chưa phải kết quả đánh giá greedy độc lập. '
        'Một seed và hai cửa sổ đầu/cuối không đủ chứng minh xu hướng tăng đều toàn kỳ.</aside>'
    )
    content += "<h3>Transition thực tế · C01</h3>"
    if demo_trace is None:
        content += '<aside class="note"><strong>Chưa có trace trong run này</strong><br>Artifact được tạo trước khi script lưu transition mẫu. Chạy lại CLI sau khi cập nhật để bổ sung trace thật.</aside>'
    else:
        transition = demo_trace["transition"]
        actual_action = int(demo_trace["actual_next_action"])
        actual_label = action_labels[actual_action]
        trace_rows = (
            ("Episode / bước / ε", f'{demo_trace["episode"]} / {demo_trace["step"]} / {demo_trace["epsilon_used"]:.6f}'),
            ("Transition (s, a, r, s′)", f'{transition["state"]}, {transition["action"]}, {transition["reward"]}, {transition["next_state"]}'),
            ("Action ε-greedy chọn tại s′ ở bước kế", f"{actual_action} · {actual_label}"),
            ("Q(s′, action đã chọn)", demo_trace["actual_next_action_q"]),
            ("max Q(s′, ·) dùng trong target", demo_trace["bootstrap_value"]),
            ("α / γ", f'{config["alpha"]} / {config["gamma"]}'),
            ("Q(s′, ·) trước update", demo_trace["next_q_row"]),
            ("Old Q(s,a)", demo_trace["old_q"]),
            ("Target Y", demo_trace["target"]),
            ("TD error δ", demo_trace["td_error"]),
            ("New Q(s,a)", demo_trace["new_q"]),
        )
        content += table("Transition được ghi trong lúc train; target Q-learning lấy max, không lấy Q của action ε-greedy đã chọn", ("Đại lượng", "Giá trị"), trace_rows)
        if demo_trace['off_policy_example']:
            content += '<aside class="note"><strong>Ví dụ off-policy quan sát được</strong><br>' + _text(
                f"Y = {transition['reward']} + {config['gamma']} × {demo_trace['bootstrap_value']:.6f} = {demo_trace['target']:.6f}; "
                f"Q mới = {demo_trace['old_q']:.6f} + {config['alpha']} × {demo_trace['td_error']:.6f} = {demo_trace['new_q']:.6f}. "
                f"Action ε-greedy tiếp theo có Q={demo_trace['actual_next_action_q']:.6f}, thấp hơn max; target vẫn dùng max."
            ) + '</aside>'
        else:
            content += '<aside class="note">Trace thật này có action kế tiếp đạt max, nên hai target trùng nhau; dùng V03 để giải thích trường hợp khác nhau. Chưa có ví dụ action kế tiếp dưới max trong trace đã lưu.</aside>'
    content += (
        '<aside class="note"><strong>Cách đọc</strong><br>'
        "Đây là một lượt demo với một seed; goal rate và diagnostics mô tả run này, "
        "không phải kết luận so sánh nhiều seed của M05.</aside>"
    )
    return _panel("N07", "Q-learning Training & C01", "Kết quả được đọc từ run do script lưu.", content)


def render_run_instructions(run_dir=None):
    content = '<aside class="note">Chưa có artifact tại ' + _text(run_dir or 'RUN_DIR chưa được chọn') + (
        '. Hãy chạy lệnh sau từ thư mục gốc, rồi gán đường dẫn run được in ra vào RUN_DIR.</aside>'
        '<pre><code>venv/bin/python -m src.lab.lab_2.src.algorithms.run_q_learning_demo</code></pre>'
    )
    return _panel('N07', 'Q-learning Training & C01', 'Chờ kết quả do bạn chạy trong terminal.', content)
