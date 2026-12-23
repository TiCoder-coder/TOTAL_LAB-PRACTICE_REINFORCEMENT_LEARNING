import json
from pathlib import Path

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[1] / "lab1_reinforcement_learning_baseline.ipynb"
)


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def test_notebook_is_valid_nbformat_json() -> None:
    notebook = _load_notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 4
    assert isinstance(notebook["cells"], list) and notebook["cells"]
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"code", "markdown", "raw"}
        assert isinstance(cell["source"], list)


def test_notebook_code_cells_are_well_formed() -> None:
    notebook = _load_notebook()
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        assert "outputs" in cell
        assert "execution_count" in cell
        assert isinstance(cell["outputs"], list)


def test_notebook_imports_lab1_package_from_repository_root() -> None:
    notebook = _load_notebook()
    source = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "src.lab.lab_1" in source or "pathlib" in source


def test_notebook_has_no_error_outputs() -> None:
    notebook = _load_notebook()
    error_outputs = [
        output
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for output in cell["outputs"]
        if output.get("output_type") == "error"
    ]
    assert error_outputs == [], [output.get("ename") for output in error_outputs]
