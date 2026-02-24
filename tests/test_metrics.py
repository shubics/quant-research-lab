"""Tests for BacktestMetrics computation."""

from __future__ import annotations

import pandas as pd

from quantlab.engine.metrics import compute_metrics


def test_monotonic_equity_zero_drawdown() -> None:
    """A strictly increasing equity curve should have max_drawdown = 0."""
    equity_df = pd.DataFrame(
        {
            "strategy_returns": [0.01] * 100,
            "equity": [(1.01) ** i for i in range(100)],
            "drawdown": [0.0] * 100,
        }
    )
    position = pd.Series([1.0] * 100)
    metrics = compute_metrics(equity_df, position)
    assert metrics.max_drawdown == 0.0


def test_positive_cagr_for_uptrend() -> None:
    """Positive equity trend should yield positive CAGR."""
    n = 1000
    equity_vals = [(1 + 0.001) ** i for i in range(n)]
    returns = [0.001] * n
    drawdown = [0.0] * n
    equity_df = pd.DataFrame(
        {
            "strategy_returns": returns,
            "equity": equity_vals,
            "drawdown": drawdown,
        }
    )
    position = pd.Series([1.0] * n)
    metrics = compute_metrics(equity_df, position)
    assert metrics.cagr > 0


def test_metrics_fields_present() -> None:
    """All expected fields should be present in BacktestMetrics."""
    equity_df = pd.DataFrame(
        {
            "strategy_returns": [0.01, -0.005, 0.02],
            "equity": [1.0, 0.995, 1.015],
            "drawdown": [0.0, -0.005, 0.0],
        }
    )
    position = pd.Series([1.0, -1.0, 1.0])
    metrics = compute_metrics(equity_df, position)
    expected_attrs = [
        "cagr",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "win_rate",
        "avg_trade_return",
        "turnover",
        "exposure",
        "profit_factor",
    ]
    for attr in expected_attrs:
        assert hasattr(metrics, attr), f"Missing: {attr}"
