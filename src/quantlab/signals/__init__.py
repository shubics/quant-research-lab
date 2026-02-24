"""Signal sub-package – strategy signal generators."""

from quantlab.signals.base import Signal
from quantlab.signals.derivative import DerivativeSignal
from quantlab.signals.fourier_fit import FourierFitSignal
from quantlab.signals.mean_reversion import MeanReversionSignal
from quantlab.signals.momentum import MomentumSignal
from quantlab.signals.zscore import ZScoreSignal

ALL_SIGNALS: list[type[Signal]] = [
    MomentumSignal,
    MeanReversionSignal,
    ZScoreSignal,
    DerivativeSignal,
    FourierFitSignal,
]

__all__ = [
    "Signal",
    "MomentumSignal",
    "MeanReversionSignal",
    "ZScoreSignal",
    "DerivativeSignal",
    "FourierFitSignal",
    "ALL_SIGNALS",
]
