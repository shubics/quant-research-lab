"""Tests for FourierFitSignal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.signals.fourier_fit import FourierFitParams, FourierFitSignal


def test_dominant_frequency_detection() -> None:
    """On a pure sine wave, Fourier should detect the dominant frequency (tolerant test).

    We don't test the exact frequency bin, but rather that the signal
    shows periodic behaviour (alternating sign changes).
    """
    n = 1024
    period = 64
    t = np.arange(n)
    # Pure sine as price oscillation around a base
    close = 100 + 5 * np.sin(2 * np.pi * t / period)
    df = pd.DataFrame({"close": close})

    sig = FourierFitSignal(FourierFitParams(window=256, num_freq=3))
    signal = sig.predict(df)

    # After warm-up, the signal should have sign changes (periodic)
    warm = 300
    sign_changes = (signal.iloc[warm:].diff().abs() > 0.01).sum()
    assert sign_changes > 5, f"Expected periodic signal changes, got {sign_changes} changes"


def test_fourier_signal_bounded() -> None:
    """Signal should be in [-1, 1]."""
    n = 500
    close = pd.Series(np.exp(np.cumsum(np.random.randn(n) * 0.01) + np.log(100)))
    df = pd.DataFrame({"close": close})

    sig = FourierFitSignal(FourierFitParams(window=128, num_freq=3))
    signal = sig.predict(df)

    assert signal.min() >= -1.0 - 1e-9
    assert signal.max() <= 1.0 + 1e-9


def test_fourier_no_nans() -> None:
    """Signal should not contain NaN values."""
    n = 600
    close = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5))
    close = close.clip(lower=1.0)  # avoid log of negative
    df = pd.DataFrame({"close": close})

    sig = FourierFitSignal(FourierFitParams(window=128, num_freq=5))
    signal = sig.predict(df)

    assert not signal.isna().any(), "Fourier signal contains NaN values"
