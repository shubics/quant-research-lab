"""Abstract base class for all trading signals."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Signal(ABC):
    """Base class that every signal must subclass.

    Contract
    --------
    - ``fit(df)`` is optional (no-op by default).  Signals that require
      training (e.g. Fourier fit) should override it.
    - ``predict(df)`` **must** return a ``pd.Series`` with values in
      ``[-1, 1]``.  Positive → long, negative → short, zero → flat.
    - ``name`` property identifies the signal in reports.
    """

    def fit(self, df: pd.DataFrame) -> None:
        """Optional training step.  Override if needed."""

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Generate signal series from price data.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain at least a ``close`` column.

        Returns
        -------
        pd.Series
            Signal in [-1, 1], same length as *df*.
        """

    @property
    def name(self) -> str:
        """Human-readable signal name (defaults to class name)."""
        return self.__class__.__name__
