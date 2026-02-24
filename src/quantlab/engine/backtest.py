"""Vectorised backtest runner.

Takes a close-price series and a signal series, applies costs and leverage,
and returns a full equity-curve DataFrame plus metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantlab.config import DEFAULT_COST_BPS, DEFAULT_LEVERAGE, DEFAULT_SLIPPAGE_BPS
from quantlab.engine.costs import CostModel
from quantlab.engine.metrics import BacktestMetrics, compute_metrics
from quantlab.engine.portfolio import apply_leverage, build_equity_curve, vol_target_position


@dataclass
class BacktestConfig:
    """Configuration for a single backtest run."""

    fee_bps: float = DEFAULT_COST_BPS
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS
    funding_bps_per_bar: float = 0.0
    leverage: float = DEFAULT_LEVERAGE
    vol_target: float | None = None
    vol_lookback: int = 168


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    config: BacktestConfig
    equity_df: pd.DataFrame
    metrics: BacktestMetrics
    position: pd.Series
    signal_name: str


def run_backtest(
    close: pd.Series,
    signal: pd.Series,
    signal_name: str = "unnamed",
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a vectorised backtest.

    Parameters
    ----------
    close : pd.Series
        Close prices (must be aligned with signal by index).
    signal : pd.Series
        Signal values in [-1, 1].
    signal_name : str
        Identifier for this signal/strategy.
    config : BacktestConfig | None
        Backtest parameters.  Defaults are applied if ``None``.

    Returns
    -------
    BacktestResult
    """
    config = config or BacktestConfig()

    # ── Build position ───────────────────────────────────────────────────────
    position = signal.copy()

    # Vol-targeting (optional)
    if config.vol_target is not None:
        returns = close.pct_change().fillna(0.0)
        position = vol_target_position(
            position, returns, config.vol_target, config.vol_lookback
        )

    # Apply leverage & clamp
    position = apply_leverage(position, config.leverage)

    # ── Costs ────────────────────────────────────────────────────────────────
    cost_model = CostModel(
        fee_bps=config.fee_bps,
        slippage_bps=config.slippage_bps,
        funding_bps_per_bar=config.funding_bps_per_bar,
    )
    cost_series = cost_model.compute_costs(position)

    # ── Equity curve ─────────────────────────────────────────────────────────
    equity_df = build_equity_curve(close, position, cost_series)

    # ── Metrics ──────────────────────────────────────────────────────────────
    metrics = compute_metrics(equity_df, position)

    return BacktestResult(
        config=config,
        equity_df=equity_df,
        metrics=metrics,
        position=position,
        signal_name=signal_name,
    )
