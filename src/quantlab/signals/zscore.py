"""Z-Score signal: rolling z-score with threshold-based entries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.signals.base import Signal


@dataclass
class ZScoreParams:
    """Parameters for z-score signal."""

    lookback: int = 72
    entry_threshold: float = 1.5
    exit_threshold: float = 0.5


class ZScoreSignal(Signal):
    """Rolling z-score signal with threshold-based position management.

    - |z| > entry_threshold → enter position (short if z > 0, long if z < 0)
    - |z| < exit_threshold → flatten
    - Between thresholds → hold current signal
    """

    def __init__(self, params: ZScoreParams | None = None) -> None:
        self.params = params or ZScoreParams()

    def predict(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        mean = close.rolling(self.params.lookback).mean()
        std = close.rolling(self.params.lookback).std().replace(0, np.nan)

        z = (close - mean) / std
        z = z.fillna(0.0)

        signal = pd.Series(0.0, index=df.index)
        pos = 0.0
        entry_th = self.params.entry_threshold
        exit_th = self.params.exit_threshold

        z_values = z.values
        sig_values = signal.values

        for i in range(len(z_values)):
            zi = z_values[i]
            if abs(zi) > entry_th:
                pos = -np.sign(zi)  # mean-revert: short high z, long low z
            elif abs(zi) < exit_th:
                pos = 0.0
            sig_values[i] = pos

        return signal

    @property
    def name(self) -> str:
        return f"ZScore(lb={self.params.lookback}, e={self.params.entry_threshold})"
