"""Tests for synthetic data generator."""

from __future__ import annotations

import pandas as pd

from quantlab.data.synthetic import SyntheticConfig, generate_synthetic_ohlcv


def test_synthetic_columns() -> None:
    """Synthetic OHLCV should have the expected columns."""
    cfg = SyntheticConfig(n_bars=100, seed=42)
    df = generate_synthetic_ohlcv(cfg)
    expected = {"timestamp", "open", "high", "low", "close", "volume"}
    assert set(df.columns) == expected


def test_synthetic_length() -> None:
    """Output length should match n_bars."""
    cfg = SyntheticConfig(n_bars=200, seed=42)
    df = generate_synthetic_ohlcv(cfg)
    assert len(df) == 200


def test_synthetic_no_nans() -> None:
    """No NaN values in synthetic data."""
    cfg = SyntheticConfig(n_bars=500, seed=42)
    df = generate_synthetic_ohlcv(cfg)
    assert not df.isna().any().any()


def test_synthetic_high_ge_low() -> None:
    """High should always be >= Low."""
    cfg = SyntheticConfig(n_bars=500, seed=42)
    df = generate_synthetic_ohlcv(cfg)
    assert (df["high"] >= df["low"]).all()


def test_synthetic_reproducibility() -> None:
    """Same seed → same data."""
    cfg1 = SyntheticConfig(n_bars=100, seed=99)
    cfg2 = SyntheticConfig(n_bars=100, seed=99)
    df1 = generate_synthetic_ohlcv(cfg1)
    df2 = generate_synthetic_ohlcv(cfg2)
    pd.testing.assert_frame_equal(df1, df2)
