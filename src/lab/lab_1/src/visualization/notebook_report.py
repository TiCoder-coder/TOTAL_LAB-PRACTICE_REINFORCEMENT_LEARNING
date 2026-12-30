"""Notebook bridge: extract rendered notebook sections into the HTML report."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from html import escape
from pathlib import Path
import re

import markdown
from matplotlib.figure import Figure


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
