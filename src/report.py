"""Render the measured results as Markdown tables."""
import pandas as pd


def table(rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    def cell(value):
        if isinstance(value, float):
            value = f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", "<br>")

    return "\n".join([
        "| " + " | ".join(map(cell, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        *("| " + " | ".join(map(cell, row)) + " |"
          for row in frame.itertuples(index=False, name=None)),
    ])


def section(title, *blocks):
    return "\n\n".join((f"### {title}", *blocks))

