"""Pure HTML renderers. Values are escaped at the presentation boundary."""

from dataclasses import asdict
from html import escape
from collections.abc import Iterable

from .theme import STYLE


def _text(value: object) -> str:
    return escape("Chưa cài" if value is None else str(value), quote=True)


def table(caption: str, headers: tuple[str, ...], rows: Iterable[tuple]) -> str:
    head = "".join(f'<th scope="col">{_text(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_text(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><caption>{_text(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _panel(section: str, title: str, description: str, content: str) -> str:
    return STYLE + f'<section class="rl2" aria-label="{_text(title)}"><header class="hero"><div class="eyebrow">Lab 02 / {_text(section)} / Nhật</div><h2>{_text(title)}</h2><p>{_text(description)}</p></header>{content}</section>'


def _metrics(items: tuple[tuple[object, str], ...]) -> str:
    return '<div class="metrics">' + "".join(f'<div class="metric"><strong>{_text(v)}</strong><span>{_text(label)}</span></div>' for v, label in items) + "</div>"


def render_runtime(report, config, schedule, working_directory) -> str:
    """Display N01 runtime, all config fields and reproducibility information."""
    content = _metrics(((report["python"], "Python đang chạy"), (report["gymnasium"], "Gymnasium"), (schedule.derivation_version, "Lịch seed")))
    content += "<h3>Runtime trong kernel</h3>" + table("Interpreter và thư viện thực tế", ("Thành phần", "Giá trị quan sát"), [("Working directory", working_directory), *report.items()])
    content += "<h3>Cấu hình thí nghiệm</h3>" + table("ExperimentConfig · toàn bộ tham số", ("Tham số", "Giá trị"), asdict(config).items())
    content += "<h3>Khả năng tái lập</h3>" + table("Bốn luồng seed độc lập", ("Luồng", "Giá trị / số lượng"), [("Base seed", schedule.base_seed), ("Training environment", schedule.train_env_seed), ("Training policy", schedule.train_policy_seed), ("Evaluation environment", len(schedule.eval_env_seeds)), ("Evaluation policy", len(schedule.eval_policy_seeds))])
    content += '<details><summary>Xem ba cặp seed đánh giá đầu tiên</summary>' + table("Seed preview", ("Evaluation index", "Environment seed", "Policy seed"), [(i, a, b) for i, (a, b) in enumerate(zip(schedule.eval_env_seeds[:3], schedule.eval_policy_seeds[:3]), 1)]) + "</details>"
    content += '<aside class="note"><strong>Đọc kết quả</strong><br>Phiên bản và interpreter được lấy từ kernel hiện tại. Các tham số training là cấu hình dự kiến. N01 chưa chạy huấn luyện.</aside>'
    return _panel("N01", "Runtime & Dependencies", "Kiểm tra môi trường thực thi trước khi bắt đầu tương tác với FrozenLake.", content)


def render_environment(metadata, transitions) -> str:
    """Display N02 metadata, indexed map, actions and measured reset/step rows."""
    content = _metrics(((metadata.n_states, "Trạng thái"), (metadata.n_actions, "Hành động"), (metadata.effective_horizon, "Bước tối đa / episode"), (metadata.is_slippery, "Slippery")))
    content += "<h3>Thông số môi trường</h3>" + table("FrozenLake metadata", ("Thuộc tính", "Giá trị"), [(k, v) for k, v in asdict(metadata).items() if k not in ("map_rows", "action_labels")])
    width = len(metadata.map_rows[0])
    kinds = {"S": "start", "F": "frozen", "H": "hole", "G": "goal"}
    labels = {"S": "Start", "F": "Frozen", "H": "Hole", "G": "Goal"}
    tiles = "".join(f'<div class="tile {kinds[tile]}" title="State {r*width+c}, row {r}, column {c}"><strong>{tile}</strong><small>s = {r*width+c}</small></div>' for r, row in enumerate(metadata.map_rows) for c, tile in enumerate(row))
    content += f'<h3>Bản đồ và chỉ số state</h3><div class="map" style="grid-template-columns:repeat({width},1fr)">{tiles}</div><div class="legend">' + "".join(f"<span><strong>{k}</strong> · {v}</span>" for k, v in labels.items()) + "</div>"
    content += f'<p>Ánh xạ theo hàng, bắt đầu từ 0. Với {width} cột, state s nằm ở hàng s // {width}, cột s % {width}.</p>'
    content += "<h3>Hướng được yêu cầu</h3>" + table("Action space", ("Action", "Hướng"), list(enumerate(metadata.action_labels)))
    rows = [(t["seed"], t["state"], t["action"], t["requested_direction"], t["next_state"], t["reward"], t["terminated"], t["truncated"]) for t in transitions]
    content += "<h3>Quan sát reset → step</h3>" + table("Các transition thực tế · reset riêng cho mỗi seed", ("Seed", "State", "Action", "Hướng", "Next state", "Reward", "Terminated", "Truncated"), rows)
    content += '<aside class="note"><strong>Vì sao cùng hướng lại đến ô khác?</strong><br>Slippery cho phép chuyển động lệch hướng. Bảng ghi hướng agent yêu cầu và ô thực tế đến. Mẫu reset/step này minh họa tương tác, chưa đo hiệu suất policy. Terminated đánh dấu kết thúc tự nhiên, truncated đánh dấu giới hạn thời gian.</aside>'
    return _panel("N02", "FrozenLake Environment", "Đọc bản đồ, liên hệ state–action và quan sát chuyển động trên mặt hồ trơn.", content)
