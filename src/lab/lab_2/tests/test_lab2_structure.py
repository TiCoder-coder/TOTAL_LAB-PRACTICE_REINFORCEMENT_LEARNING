from pathlib import Path


LAB_ROOT = Path(__file__).parents[1]


def test_lab2_has_required_layers():
    expected = ("config", "notebook", "reports", "src")
    assert all((LAB_ROOT / name).is_dir() for name in expected)

