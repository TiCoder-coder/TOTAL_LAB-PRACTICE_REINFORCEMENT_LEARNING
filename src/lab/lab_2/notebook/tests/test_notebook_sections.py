import html
import json
import re
from pathlib import Path


def test_notebook_contains_n00_n01_n02():
    notebook = Path(__file__).parents[1] / "lab2_frozenlake.ipynb"
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in payload["cells"])
    assert all(section in text for section in ("N00", "N01", "N02"))


def test_e01_notebook_report():
    directory = Path(__file__).parents[1]
    cells = json.loads((directory / "lab2_frozenlake.ipynb").read_text(encoding="utf-8"))["cells"]
    sections = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    headings = [s.splitlines()[0].split(" ·")[0] for s in sections if s.startswith("## N")]
    assert headings == [f"## N{i:02}" for i in range(1, 16)]
    start = next(i for i, c in enumerate(cells) if "".join(c["source"]).startswith("## N10"))
    code = [c for c in cells[start:] if c["cell_type"] == "code"]
    assert len(code) >= 6 and all(c["outputs"] for c in code)
    outputs = [o for c in code for o in c["outputs"]]
    assert not any(o["output_type"] == "error" for o in outputs)
    assert sum("image/png" in o.get("data", {}) for o in outputs) == 6
    assert (directory / "policy.html").is_file()
    assert any("srcdoc=" in "".join(o.get("data", {}).get("text/html", [])) for o in outputs)


def test_e01_numbered_tables():
    notebook = Path(__file__).parents[1] / "lab2_frozenlake.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    numbers = []
    for cell in cells:
        if cell["cell_type"] == "markdown":
            numbers.extend(re.findall(r"^\*\*Bảng (\d+\.\d+)\.", "".join(cell["source"]), re.M))
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", []))
            numbers.extend(re.findall(r'<table aria-label="Bảng (\d+\.\d+)\.', html))
    assert numbers == [
        f"{section}.{index}"
        for section in range(10, 16)
        for index in range(1, 6 if section == 10 else 3)
    ]


def test_unified_section_outputs():
    path = Path(__file__).parents[1] / "lab2_frozenlake.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sections = []
    for cell in cells:
        for output in cell.get("outputs", []):
            markup = "".join(output.get("data", {}).get("text/html", []))
            if "<table" in markup:
                assert 'class="rl2"' in markup and "<style>" in markup
            sections.extend(re.findall(r'<section class="rl2" data-section="(N\d+)"', markup))
    assert sections == [f"N{i:02}" for i in range(1, 16)]


def test_e01_figure_references_and_replay():
    directory = Path(__file__).parents[1]
    cells = json.loads((directory / "lab2_frozenlake.ipynb").read_text(encoding="utf-8"))["cells"]
    expected = {"N10": [1], "N11": [2, 3], "N12": [4], "N13": [5], "N14": [6], "N15": [7]}
    section = None
    shown = []
    for cell in cells:
        source = "".join(cell["source"])
        heading = re.match(r"## (N1[0-5]) ·", source)
        if heading:
            section = heading[1]
            assert [int(i) for i in re.findall(r"Hình (\d+)\b", source)] == expected[section]
        if not section or cell["cell_type"] != "code":
            continue
        numbers = [int(i) for i in re.findall(r"show_chart\((\d+)\)", source)]
        assert sum("image/png" in o.get("data", {}) for o in cell["outputs"]) == len(numbers)
        shown.extend(numbers)
        for output in cell["outputs"]:
            markup = "".join(output.get("data", {}).get("text/html", []))
            if 'srcdoc="' in markup:
                assert section == "N15"
                embedded = html.unescape(markup.split('srcdoc="', 1)[1].split('"></iframe>', 1)[0])
                assert embedded == (directory / "policy.html").read_text(encoding="utf-8")
                shown.append(7)
    assert shown == list(range(1, 8))

