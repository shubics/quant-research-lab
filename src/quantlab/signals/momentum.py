"""Momentum signal: rolling returns → tanh scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.signals.base import Signal


@dataclass
class MomentumParams:
    """Parameters for momentum signal."""

    lookback: int = 48  # bars
    scale: float = 1.0  # tanh pre-scaling factor


class MomentumSignal(Signal):
    """Rolling-return momentum with tanh compression to [-1, 1].

    signal = tanh(scale × rolling_return)

    Parameters
    ----------
    params : MomentumParams
        Lookback and scaling configuration.
    """

    def __init__(self, params: MomentumParams | None = None) -> None:
        self.params = params or MomentumParams()

    def predict(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        rolling_ret = close.pct_change(self.params.lookback)
        raw = self.params.scale * rolling_ret
        signal = pd.Series(np.tanh(raw), index=df.index)
        return signal.fillna(0.0)

    @property
    def name(self) -> str:
        return f"Momentum(lb={self.params.lookback})"
