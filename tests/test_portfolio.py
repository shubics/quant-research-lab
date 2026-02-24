"""Tests for portfolio functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.engine.portfolio import apply_leverage, build_equity_curve


def test_leverage_scales_position() -> None:
    """Position should be multiplied by leverage."""
    pos = pd.Series([0.5, -0.5, 1.0])
    scaled = apply_leverage(pos, leverage=2.0, max_leverage=5.0)
    expected = pd.Series([1.0, -1.0, 2.0])
    pd.testing.assert_series_equal(scaled, expected)


def test_leverage_clamped() -> None:
    """Position should be clamped to max_leverage."""
    pos = pd.Series([1.0, -1.0])
    scaled = apply_leverage(pos, leverage=10.0, max_leverage=3.0)
    assert scaled.abs().max() <= 3.0


def test_equity_curve_length() -> None:
    """Equity curve should have the same length as input."""
    close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
    position = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])
    cost = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
    eq = build_equity_curve(close, position, cost)
    assert len(eq) == 5


def test_equity_curve_starts_near_one() -> None:
    """First equity value should be ~1.0 (depending on first return)."""
    close = pd.Series([100.0, 100.0, 100.0])
    position = pd.Series([1.0, 1.0, 1.0])
    cost = pd.Series([0.0, 0.0, 0.0])
    eq = build_equity_curve(close, position, cost)
    assert abs(eq["equity"].iloc[0] - 1.0) < 0.01
