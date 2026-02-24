"""Transaction cost model.

Supports fixed commission (bps), slippage proportional to turnover,
and an optional funding rate for leveraged positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    """Simple cost model for vectorised backtesting.

    Parameters
    ----------
    fee_bps : float
        One-way trading fee in basis points.
    slippage_bps : float
        Slippage in basis points, applied per unit of turnover.
    funding_bps_per_bar : float
        Funding cost per bar in bps (e.g. for perpetual futures).
        Set to 0 for spot.
    """

    fee_bps: float = 5.0
    slippage_bps: float = 2.5
    funding_bps_per_bar: float = 0.0

    @property
    def fee_frac(self) -> float:
        """Fee as a fraction (not bps)."""
        return self.fee_bps / 10_000

    @property
    def slippage_frac(self) -> float:
        """Slippage as a fraction."""
        return self.slippage_bps / 10_000

    @property
    def funding_frac(self) -> float:
        """Funding cost per bar as a fraction."""
        return self.funding_bps_per_bar / 10_000

    def compute_costs(
        self,
        position: pd.Series,
    ) -> pd.Series:
        """Compute per-bar costs given a position series.

        Parameters
        ----------
        position : pd.Series
            Position at each bar (e.g. -1, 0, 1 or continuous).

        Returns
        -------
        pd.Series
            Non-negative cost series (fractions, not bps).
        """
        turnover = position.diff().abs().fillna(0.0)

        trade_cost = turnover * (self.fee_frac + self.slippage_frac)
        funding_cost = position.abs() * self.funding_frac

        return trade_cost + funding_cost

    def total_cost(self, position: pd.Series) -> float:
        """Sum of all costs over the backtest horizon."""
        return float(self.compute_costs(position).sum())

    def turnover(self, position: pd.Series) -> float:
        """Total absolute turnover."""
        return float(position.diff().abs().sum())
