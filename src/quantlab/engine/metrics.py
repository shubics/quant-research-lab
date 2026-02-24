"""Performance metrics for backtest evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.config import HOURS_PER_YEAR


@dataclass
class BacktestMetrics:
    """Container for all computed performance metrics."""

    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    win_rate: float
    avg_trade_return: float
    turnover: float
    exposure: float
    profit_factor: float
    total_return: float
    n_bars: int


def compute_metrics(
    equity_df: pd.DataFrame,
    position: pd.Series,
    bars_per_year: int = HOURS_PER_YEAR,
) -> BacktestMetrics:
    """Compute comprehensive performance metrics.

    Parameters
    ----------
    equity_df : pd.DataFrame
        Output of ``build_equity_curve`` with columns
        ``strategy_returns``, ``equity``, ``drawdown``.
    position : pd.Series
        Position series (for turnover & exposure).
    bars_per_year : int
        Number of bars per year for annualisation.

    Returns
    -------
    BacktestMetrics
    """
    strat_ret = equity_df["strategy_returns"]
    equity = equity_df["equity"]
    n = len(strat_ret)

    # ── Total & CAGR ────────────────────────────────────────────────────────
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    n_years = n / bars_per_year
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / max(n_years, 1e-9)) - 1)

    # ── Risk metrics ─────────────────────────────────────────────────────────
    mean_ret = float(strat_ret.mean())
    std_ret = float(strat_ret.std())
    downside_std = float(strat_ret[strat_ret < 0].std()) if (strat_ret < 0).any() else 1e-9

    sharpe = float(mean_ret / max(std_ret, 1e-9) * np.sqrt(bars_per_year))
    sortino = float(mean_ret / max(downside_std, 1e-9) * np.sqrt(bars_per_year))

    # ── Drawdown ─────────────────────────────────────────────────────────────
    max_drawdown = float(equity_df["drawdown"].min())  # negative value

    calmar = float(cagr / max(abs(max_drawdown), 1e-9))

    # ── Trade-level ──────────────────────────────────────────────────────────
    trades = strat_ret[strat_ret != 0]
    win_rate = float((trades > 0).mean()) if len(trades) > 0 else 0.0
    avg_trade = float(trades.mean()) if len(trades) > 0 else 0.0

    gross_profit = float(trades[trades > 0].sum()) if (trades > 0).any() else 0.0
    gross_loss = float(trades[trades < 0].sum()) if (trades < 0).any() else 1e-9
    profit_factor = float(gross_profit / max(abs(gross_loss), 1e-9))

    # ── Turnover & exposure ──────────────────────────────────────────────────
    turnover = float(position.diff().abs().sum())
    exposure = float(position.abs().gt(0).mean())

    return BacktestMetrics(
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        calmar=calmar,
        win_rate=win_rate,
        avg_trade_return=avg_trade,
        turnover=turnover,
        exposure=exposure,
        profit_factor=profit_factor,
        total_return=total_return,
        n_bars=n,
    )
