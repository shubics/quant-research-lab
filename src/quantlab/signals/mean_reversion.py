"""Mean-reversion signal: deviation from rolling mean → z-score → short/long."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.signals.base import Signal


@dataclass
class MeanReversionParams:
    """Parameters for mean-reversion signal."""

    lookback: int = 168  # rolling mean window (e.g. 1 week @1h)
    zscore_cap: float = 3.0  # clip z-score before scaling


class MeanReversionSignal(Signal):
    """Mean-reversion: z-score of (price − SMA), inverted.

    When price is above the mean → short (negative signal).
    When price is below the mean → long (positive signal).

    signal = −tanh(zscore / zscore_cap)
    """

    def __init__(self, params: MeanReversionParams | None = None) -> None:
        self.params = params or MeanReversionParams()

    def predict(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        sma = close.rolling(self.params.lookback).mean()
        std = close.rolling(self.params.lookback).std()
        std = std.replace(0, np.nan)

        zscore = (close - sma) / std
        zscore = zscore.clip(-self.params.zscore_cap, self.params.zscore_cap)

        # Invert: high z-score → short
        signal = pd.Series(-np.tanh(zscore / self.params.zscore_cap), index=df.index)
        return signal.fillna(0.0)

    @property
    def name(self) -> str:
        return f"MeanReversion(lb={self.params.lookback})"
