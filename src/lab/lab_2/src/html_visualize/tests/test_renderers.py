from src.lab.lab_2.src.html_visualize.renderers import table


def test_table_renderer_returns_html_and_escapes_cells():
    html = table("States", ("label", "value"), (("<state>", 1),))
    assert "<table" in html
    assert "&lt;state&gt;" in html

