import json
from pathlib import Path


def test_notebook_contains_n00_n01_n02():
    notebook = Path(__file__).parents[1] / "lab2_frozenlake.ipynb"
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in payload["cells"])
    assert all(section in text for section in ("N00", "N01", "N02"))

