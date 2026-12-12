"""Helpers that write backtest results into the README so numbers are never typed by hand."""
import pandas as pd

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def table_to_markdown(table: pd.DataFrame, index_name: str = "Strategy") -> str:
    """Render a results DataFrame as a GitHub-flavoured Markdown table."""
    cols = list(table.columns)
    lines = [
        "| " + " | ".join([index_name] + cols) + " |",
        "|" + "---|" * (len(cols) + 1),
    ]
    for name, row in table.iterrows():
        lines.append("| " + " | ".join([str(name)] + [f"{v:.3f}" for v in row.values]) + " |")
    return "\n".join(lines)


def update_readme(path: str, markdown_table: str) -> bool:
    """Replace everything between the RESULTS markers. Returns False if markers are missing."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{head}{START}\n{markdown_table}\n{END}{tail}")
    return True
