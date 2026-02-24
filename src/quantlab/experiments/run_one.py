"""Run a single signal through the backtest engine."""

from __future__ import annotations

import pandas as pd

from quantlab.engine.backtest import BacktestConfig, BacktestResult, run_backtest
from quantlab.signals.base import Signal


def run_one(
    df: pd.DataFrame,
    signal: Signal,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Convenience wrapper: fit (if needed), predict, backtest.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``close`` column.
    signal : Signal
        Strategy signal instance.
    config : BacktestConfig | None
        Backtest configuration.

    Returns
    -------
    BacktestResult
    """
    signal.fit(df)
    sig = signal.predict(df)
    return run_backtest(
        close=df["close"],
        signal=sig,
        signal_name=signal.name,
        config=config,
    )
