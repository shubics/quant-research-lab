"""Portfolio construction: equity curve, leverage clamping, vol-targeting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.config import DEFAULT_LEVERAGE, MAX_LEVERAGE


def apply_leverage(
    position: pd.Series,
    leverage: float = DEFAULT_LEVERAGE,
    max_leverage: float = MAX_LEVERAGE,
) -> pd.Series:
    """Scale position by leverage and clamp to max allowed.

    Parameters
    ----------
    position : pd.Series
        Raw position in [-1, 1].
    leverage : float
        Desired leverage multiplier.
    max_leverage : float
        Hard cap on absolute position.

    Returns
    -------
    pd.Series
        Leveraged & clamped position.
    """
    scaled = position * leverage
    return scaled.clip(-max_leverage, max_leverage)


def vol_target_position(
    position: pd.Series,
    returns: pd.Series,
    target_vol: float,
    lookback: int = 168,
) -> pd.Series:
    """Scale position to achieve *target_vol* annualised volatility.

    Uses a rolling realised-vol estimate.

    Parameters
    ----------
    position : pd.Series
        Raw position.
    returns : pd.Series
        Log or simple returns of the asset.
    target_vol : float
        Target annualised volatility (e.g. 0.15 for 15 %).
    lookback : int
        Rolling window for vol estimate (in bars).

    Returns
    -------
    pd.Series
        Rescaled position.
    """
    rolling_vol = returns.rolling(lookback).std() * np.sqrt(8760)
    rolling_vol = rolling_vol.replace(0, np.nan).ffill().bfill()
    scale = target_vol / rolling_vol
    return (position * scale).clip(-MAX_LEVERAGE, MAX_LEVERAGE)


def build_equity_curve(
    close: pd.Series,
    position: pd.Series,
    cost_series: pd.Series,
) -> pd.DataFrame:
    """Build an equity curve from close prices, position, and costs.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    position : pd.Series
        Position at each bar (aligned index with close).
    cost_series : pd.Series
        Per-bar cost (fraction).

    Returns
    -------
    pd.DataFrame
        Columns: ``returns``, ``strategy_returns``, ``equity``, ``drawdown``.
    """
    asset_returns = close.pct_change().fillna(0.0)

    # Strategy return = position[t-1] * asset_return[t] - cost[t]
    strategy_returns = position.shift(1).fillna(0.0) * asset_returns - cost_series

    equity = (1 + strategy_returns).cumprod()
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max

    return pd.DataFrame(
        {
            "returns": asset_returns,
            "strategy_returns": strategy_returns,
            "equity": equity,
            "drawdown": drawdown,
        }
    )
