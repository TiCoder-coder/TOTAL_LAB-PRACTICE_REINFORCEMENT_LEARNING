"""Shared, self-contained presentation for Lab 2 notebook outputs."""

from html import escape

OWNERS = {
    "N01": "M01 · Nhật", "N02": "M01 · Nhật",
    "N03": "M02 · Minh", "N04": "M02 · Minh", "N05": "M02 · Minh",
    "N06": "M03 · Viên", "N07": "M03 · Viên",
    "N08": "M04 · Lạc", "N09": "M04 · Lạc",
    **{f"N{i}": "M05 · Thường" for i in range(10, 16)},
}

STYLE = """<style>
.rl2 {
  --ink:#142f43; --accent:#166b87; --muted:#476375; --edge:#d8e5ea;
  background:#fff; color:var(--ink); font:14px/1.55 system-ui,sans-serif;
  font-variant-numeric:tabular-nums; color-scheme:light; text-align:left;
  padding:clamp(12px,2vw,24px); border:1px solid var(--edge); border-radius:14px;
  margin:10px 0; width:100%; min-width:0; overflow-wrap:anywhere; white-space:normal;
  container-type:inline-size;
}
.rl2,.rl2 * {box-sizing:border-box}
.rl2[data-section="N08"],.rl2[data-section="N09"] {--accent:#ae4b21}
.rl2 .hero {border-top:4px solid var(--accent); padding:16px 14px 12px; margin-bottom:14px;
  border-bottom:1px solid var(--edge); background:linear-gradient(90deg,#eef6f8,#fff)}
.rl2 .eyebrow {display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;
  color:var(--accent);font-size:12px;letter-spacing:.06em;font-weight:700}
.rl2 .hero h2 {color:var(--ink);font-size:clamp(19px,2.4vw,25px);line-height:1.25;
  letter-spacing:-.02em;margin:7px 0;border:0;padding:0;font-weight:720}
.rl2 h3 {font-size:16px;line-height:1.4;color:var(--ink);margin:21px 0 9px;font-weight:700}
.rl2 p {color:var(--muted);margin:5px 0}
.rl2 .metrics {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(155px,100%),1fr));
  gap:10px;margin:14px 0 18px}
.rl2 .metric {background:#f3f8fa;border-radius:9px;padding:12px 14px;min-width:0}
.rl2 .metric strong {display:block;font-size:21px;line-height:1.3;color:var(--accent)}
.rl2 .metric span,.rl2 .foot {font-size:13px;color:var(--muted)}
.rl2 .scroll {overflow:auto;max-height:500px;border:1px solid var(--edge);
  border-radius:9px;background:#fff;margin:10px 0;max-width:100%}
.rl2 table {border-collapse:separate;border-spacing:0;width:100%;margin:0!important;
  font:13px/1.45 system-ui,sans-serif!important;font-variant-numeric:tabular-nums!important;
  color:var(--ink)!important;background:#fff!important;text-align:left}
.rl2 caption {caption-side:top;text-align:left;padding:12px 14px;font-size:14px;
  font-weight:700;color:var(--ink);background:#f1f7f9}
.rl2 table :is(th,td) {text-align:left!important;padding:10px 12px!important;
  vertical-align:middle;white-space:normal;word-break:normal;border:0!important}
.rl2 thead th {position:sticky;top:0;z-index:1;background:#16445b!important;color:white!important;
  font-weight:650;min-width:7em;overflow-wrap:normal}
.rl2 tbody td {background:transparent!important;color:var(--ink)!important;border-bottom:1px solid #e4edf1!important}
.rl2 tbody tr:nth-child(odd) {background:white!important}
.rl2 tbody tr:nth-child(even) {background:#f5f9fb!important}
.rl2 tbody tr:hover {background:#e6f3f6!important}
.rl2 .numeric :is(td,th):not(:first-child) {text-align:center!important}
.rl2 .numeric td {white-space:nowrap}
.rl2 .path {width:220px;white-space:normal}
.rl2 .note {padding:12px 16px;border-left:4px solid var(--accent);background:#eff6f8;
  border-radius:0 8px 8px 0;margin-top:16px}
.rl2 code {color:var(--ink);background:#e4eff4;white-space:pre-wrap}
.rl2 .map {display:grid;gap:7px;width:min(100%,440px);margin:16px auto}
.rl2 .tile {aspect-ratio:1;min-width:0;display:flex;align-items:center;justify-content:center;
  flex-direction:column;background:#eaf4fa;border:1px solid #c4dae6;border-radius:9px;color:#16445b}
.rl2 .policy-map .tile {min-height:90px;aspect-ratio:auto;padding:5px;text-align:center}
.rl2 .policy-map .tile span {font-size:11px;font-weight:650}
.rl2 .tile.unvisited {opacity:.7}
.rl2 .tile strong {font-size:22px}
.rl2 .tile small {font-size:11px}
.rl2 .tile.hole {background:#983e2c;color:#fff}
.rl2 .tile.goal {background:#127568;color:#fff}
.rl2 .tile.start {border:3px solid #166b87}
.rl2 .legend {display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:13px}
.rl2 summary {cursor:pointer;font-weight:650;color:var(--accent);padding:9px 0}
.rl2 :is(summary,.scroll):focus-visible {outline:2px solid var(--accent);outline-offset:2px}
@container (max-width:520px) {
  .rl2 .metrics {grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
  .rl2 .metric {padding:9px}
  .rl2 .metric strong {font-size:17px}
  .rl2 .tile strong {font-size:17px}
  .rl2 .tile small {font-size:10px}
  .rl2 .map {gap:4px}
  .rl2 table :is(td,th) {padding:8px!important}
}
@media print {.rl2 .scroll {max-height:none;overflow:visible}}
</style>"""


def panel(section: str, title: str, description: str, content: str) -> str:
    """Wrap trusted renderer markup. Each notebook output can render in isolation."""
    owner = OWNERS[section]
    return (
        STYLE + f'<section class="rl2" data-section="{section}" aria-label="{section} {escape(title)}">'
        f'<header class="hero"><div class="eyebrow"><span>LAB 02 / {section}</span>'
        f'<span>{owner}</span></div><h2>{escape(title)}</h2><p>{escape(description)}</p></header>'
        f'{content}</section>'
    )


def continuation(content: str) -> str:
    """Style a second table output after a figure without duplicating the heading."""
    return STYLE + f'<div class="rl2">{content}</div>'


def metrics(items: tuple[tuple[object, str], ...]) -> str:
    cards = []
    for value, label in items:
        text = f"{value:,}".replace(",", ".") if type(value) is int else str(value)
        cards.append(f'<div class="metric"><strong>{escape(text)}</strong><span>{escape(label)}</span></div>')
    return '<div class="metrics">' + "".join(cards) + "</div>"
