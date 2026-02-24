"""Compare all registered signals on the same dataset & config."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from quantlab.engine.backtest import BacktestConfig, BacktestResult
from quantlab.experiments.run_one import run_one
from quantlab.signals import ALL_SIGNALS
from quantlab.signals.base import Signal


def compare_signals(
    df: pd.DataFrame,
    signals: list[Signal] | None = None,
    config: BacktestConfig | None = None,
) -> tuple[list[BacktestResult], pd.DataFrame]:
    """Run all signals and return results + summary table.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with ``close`` column.
    signals : list[Signal] | None
        Signal instances.  Defaults to one instance per ``ALL_SIGNALS``.
    config : BacktestConfig | None
        Shared backtest configuration.

    Returns
    -------
    tuple[list[BacktestResult], pd.DataFrame]
        List of results and a summary DataFrame.
    """
    if signals is None:
        signals = [cls() for cls in ALL_SIGNALS]

    results: list[BacktestResult] = []
    rows: list[dict] = []

    for sig in signals:
        res = run_one(df, sig, config)
        results.append(res)
        m = asdict(res.metrics)
        m["signal"] = res.signal_name
        rows.append(m)

    summary = pd.DataFrame(rows)
    # Reorder columns
    cols = ["signal"] + [c for c in summary.columns if c != "signal"]
    summary = summary[cols]

    return results, summary
