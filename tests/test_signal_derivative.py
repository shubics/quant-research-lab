"""Tests for DerivativeSignal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.signals.derivative import DerivativeParams, DerivativeSignal


def test_linear_trend_positive_signal() -> None:
    """On a linearly increasing series, the derivative signal should be mostly positive."""
    n = 500
    close = pd.Series(np.linspace(100, 200, n))
    df = pd.DataFrame({"close": close})

    sig = DerivativeSignal(DerivativeParams(diff_order=1, smooth_window=10))
    signal = sig.predict(df)

    # After warm-up, signal should be predominantly positive
    warm_up = 100
    positive_frac = (signal.iloc[warm_up:] > 0).mean()
    assert positive_frac > 0.7, f"Expected >70% positive, got {positive_frac:.1%}"


def test_signal_bounded() -> None:
    """Signal values should be in [-1, 1] (tanh output)."""
    n = 500
    close = pd.Series(np.exp(np.cumsum(np.random.randn(n) * 0.01) + np.log(100)))
    df = pd.DataFrame({"close": close})

    sig = DerivativeSignal()
    signal = sig.predict(df)

    assert signal.min() >= -1.0 - 1e-9
    assert signal.max() <= 1.0 + 1e-9


def test_signal_length_matches_input() -> None:
    """Signal should have same length as input DataFrame."""
    df = pd.DataFrame({"close": np.arange(100, 400, dtype=float)})
    sig = DerivativeSignal()
    signal = sig.predict(df)
    assert len(signal) == len(df)
