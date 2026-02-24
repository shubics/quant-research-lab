"""Common type aliases used across the project."""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

# A 1-D array of floats (numpy or pandas)
ArrayLike = Union[np.ndarray, pd.Series]

# OHLCV DataFrame – must contain at least "timestamp" and "close"
OHLCVFrame = pd.DataFrame

# Signal series: values in [-1, 1]
SignalSeries = pd.Series
