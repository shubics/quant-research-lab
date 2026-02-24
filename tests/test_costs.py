"""Tests for CostModel."""

from __future__ import annotations

import pandas as pd

from quantlab.engine.costs import CostModel


def test_zero_cost_when_no_trades() -> None:
    """If position never changes, trade cost should be zero."""
    pos = pd.Series([1.0] * 100)
    model = CostModel(fee_bps=10, slippage_bps=5, funding_bps_per_bar=0)
    costs = model.compute_costs(pos)
    # First bar has a diff from NaN→1.0, rest are zero
    assert costs.iloc[1:].sum() == 0.0


def test_cost_increases_with_turnover() -> None:
    """More position changes → higher total cost."""
    # Low turnover: flat position
    pos_low = pd.Series([1.0] * 100)
    # High turnover: alternating
    pos_high = pd.Series([1.0, -1.0] * 50)

    model = CostModel(fee_bps=10, slippage_bps=5)
    cost_low = model.total_cost(pos_low)
    cost_high = model.total_cost(pos_high)

    assert cost_high > cost_low


def test_funding_cost_scales_with_position() -> None:
    """Funding cost should increase with position size."""
    pos_small = pd.Series([0.5] * 100)
    pos_large = pd.Series([2.0] * 100)

    model = CostModel(fee_bps=0, slippage_bps=0, funding_bps_per_bar=1.0)
    cost_small = model.total_cost(pos_small)
    cost_large = model.total_cost(pos_large)

    assert cost_large > cost_small
