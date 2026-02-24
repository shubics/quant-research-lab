"""Derivative-based signal: finite differences + smoothing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.signals.base import Signal


@dataclass
class DerivativeParams:
    """Parameters for derivative signal."""

    diff_order: int = 1  # 1st or 2nd derivative
    smooth_window: int = 12  # rolling median/mean smoothing
    smooth_method: str = "median"  # "median" or "mean"
    scale: float = 1.0  # tanh pre-scaling


class DerivativeSignal(Signal):
    """Numerical derivative of log-price with smoothing.

    1. Compute n-th order finite differences of log(close).
    2. Smooth with rolling median or mean.
    3. Scale with tanh to [-1, 1].
    """

    def __init__(self, params: DerivativeParams | None = None) -> None:
        self.params = params or DerivativeParams()

    def predict(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        log_price = np.log(close)

        # Finite differences
        deriv = log_price.copy()
        for _ in range(self.params.diff_order):
            deriv = deriv.diff()

        # Smoothing
        if self.params.smooth_method == "median":
            smoothed = deriv.rolling(self.params.smooth_window).median()
        else:
            smoothed = deriv.rolling(self.params.smooth_window).mean()

        # Normalise to unit-ish scale
        rolling_std = smoothed.rolling(self.params.smooth_window * 4).std()
        rolling_std = rolling_std.replace(0, np.nan).ffill().bfill()
        normalised = smoothed / rolling_std.clip(lower=1e-12)

        signal = pd.Series(np.tanh(self.params.scale * normalised), index=df.index)
        return signal.fillna(0.0)

    @property
    def name(self) -> str:
        return f"Derivative(d={self.params.diff_order}, sm={self.params.smooth_window})"
