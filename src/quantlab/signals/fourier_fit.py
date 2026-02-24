"""Fourier-fit signal: band-limited FFT reconstruction → trend / phase signal.

Approach
--------
1. Take a rolling window of log-prices.
2. Apply FFT, keep only the *num_freq* strongest low-frequency components.
3. Inverse-FFT to reconstruct the smoothed curve.
4. Signal = sign of the slope of the reconstructed curve (or tanh-scaled slope).

Notes on over-fit
-----------------
- Larger *window* → smoother but slower to adapt.
- Fewer *num_freq* → less risk of fitting noise.
- A Hann window is applied to reduce spectral leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.signals.base import Signal


@dataclass
class FourierFitParams:
    """Parameters for Fourier-fit signal."""

    window: int = 256  # rolling FFT window
    num_freq: int = 5  # number of dominant frequencies to keep
    scale: float = 1.0  # tanh pre-scaling for slope signal


class FourierFitSignal(Signal):
    """Band-limited FFT reconstruction of log-price.

    The signal is the tanh-scaled slope of the reconstructed curve,
    giving a smoothed trend / phase indicator.
    """

    def __init__(self, params: FourierFitParams | None = None) -> None:
        self.params = params or FourierFitParams()

    def predict(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"].values.astype(float)
        n = len(close)
        w = self.params.window
        nf = self.params.num_freq
        signal = np.zeros(n)

        log_price = np.log(close)

        for i in range(w, n):
            segment = log_price[i - w : i]

            # Apply Hann window to reduce leakage
            hann = np.hanning(w)
            windowed = (segment - segment.mean()) * hann

            # FFT
            fft_vals = np.fft.rfft(windowed)
            magnitudes = np.abs(fft_vals)

            # Keep only top num_freq (skip DC = index 0)
            if len(magnitudes) > 1:
                indices = np.argsort(magnitudes[1:])[::-1][:nf] + 1
                filtered = np.zeros_like(fft_vals)
                filtered[indices] = fft_vals[indices]

                # Reconstruct
                reconstructed = np.fft.irfft(filtered, n=w)

                # Slope at the end of the window
                slope = reconstructed[-1] - reconstructed[-2]
            else:
                slope = 0.0

            signal[i] = slope

        # Normalise
        signal_series = pd.Series(signal, index=df.index)
        rolling_std = signal_series.rolling(w).std().replace(0, np.nan).ffill().bfill()
        normalised = signal_series / rolling_std.clip(lower=1e-12)

        result = pd.Series(np.tanh(self.params.scale * normalised), index=df.index)
        return result.fillna(0.0)

    @property
    def name(self) -> str:
        return f"FourierFit(w={self.params.window}, nf={self.params.num_freq})"
