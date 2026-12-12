import pandas as pd

from src import report


def _table():
    return pd.DataFrame({"Sharpe": [0.5, 0.75]}, index=["Equal weight", "Min var"])


def test_markdown_table_format():
    md = report.table_to_markdown(_table())
    lines = md.splitlines()
    assert lines[0] == "| Strategy | Sharpe |"
    assert lines[1] == "|---|---|"
    assert lines[2] == "| Equal weight | 0.500 |"


def test_update_readme_replaces_only_marked_block(tmp_path):
    p = tmp_path / "README.md"
    p.write_text(f"before\n{report.START}\nold\n{report.END}\nafter\n", encoding="utf-8")
    assert report.update_readme(str(p), "NEW")
    text = p.read_text(encoding="utf-8")
    assert "NEW" in text and "old" not in text
    assert text.startswith("before\n") and text.endswith("after\n")


def test_update_readme_without_markers_is_a_noop(tmp_path):
    p = tmp_path / "README.md"
    p.write_text("no markers here", encoding="utf-8")
    assert report.update_readme(str(p), "NEW") is False
    assert p.read_text(encoding="utf-8") == "no markers here"
