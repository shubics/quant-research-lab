"""Table formatting for results: CSV and Markdown."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def to_markdown(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Convert a DataFrame to a Markdown table string.

    Parameters
    ----------
    df : pd.DataFrame
        Summary table.
    float_fmt : str
        Format string for floats.

    Returns
    -------
    str
        Markdown-formatted table.
    """
    return df.to_markdown(index=False, floatfmt=float_fmt)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Save DataFrame to CSV, creating parent dirs if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_markdown_report(
    summary_df: pd.DataFrame,
    path: str | Path,
    title: str = "Signal Comparison Report",
) -> Path:
    """Write a Markdown report with summary table.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Metrics summary.
    path : str | Path
        Output path (e.g. ``reports/summary.md``).
    title : str
        Report title.

    Returns
    -------
    Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# {title}",
        "",
        "> **Disclaimer**: This is research code. Not financial advice.",
        "",
        "## Results",
        "",
        to_markdown(summary_df),
        "",
        "## Plots",
        "",
        "![Equity Curves](equity_curves.png)",
        "",
        "![Drawdowns](drawdowns.png)",
        "",
    ]
    path.write_text("\n".join(lines))
    return path
