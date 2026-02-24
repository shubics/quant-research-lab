"""Smoke test for the end-to-end backtest pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.data.synthetic import SyntheticConfig, generate_synthetic_ohlcv
from quantlab.engine.backtest import BacktestConfig, run_backtest
from quantlab.signals.momentum import MomentumSignal


def test_backtest_no_nans() -> None:
    """Full backtest pipeline should produce no NaN values in equity curve."""
    df = generate_synthetic_ohlcv(SyntheticConfig(n_bars=1000, seed=42))
    sig = MomentumSignal()
    signal = sig.predict(df)
    result = run_backtest(df["close"], signal, "test_momentum")

    assert not result.equity_df["equity"].isna().any()
    assert not result.equity_df["strategy_returns"].isna().any()


def test_backtest_equity_length() -> None:
    """Equity curve length should match input length."""
    df = generate_synthetic_ohlcv(SyntheticConfig(n_bars=500, seed=42))
    sig = MomentumSignal()
    signal = sig.predict(df)
    result = run_backtest(df["close"], signal, "test")

    assert len(result.equity_df) == 500


def test_backtest_equity_positive() -> None:
    """Equity should never go negative (under normal cost assumptions)."""
    df = generate_synthetic_ohlcv(SyntheticConfig(n_bars=1000, seed=42))
    sig = MomentumSignal()
    signal = sig.predict(df)
    config = BacktestConfig(fee_bps=5, slippage_bps=2)
    result = run_backtest(df["close"], signal, "test", config)

    assert (result.equity_df["equity"] > 0).all()


def test_backtest_deterministic() -> None:
    """Same inputs should produce identical results."""
    df = generate_synthetic_ohlcv(SyntheticConfig(n_bars=500, seed=42))
    sig = MomentumSignal()
    signal = sig.predict(df)

    r1 = run_backtest(df["close"], signal, "test")
    r2 = run_backtest(df["close"], signal, "test")

    pd.testing.assert_series_equal(r1.equity_df["equity"], r2.equity_df["equity"])
