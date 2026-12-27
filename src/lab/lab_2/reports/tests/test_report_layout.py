from pathlib import Path


def test_report_assets_directory_exists():
    assert (Path(__file__).parents[1] / "assets").is_dir()

