"""Tests for walk-forward splitting."""

from __future__ import annotations

import pandas as pd

from quantlab.engine.walk_forward import expanding_walk_forward, rolling_walk_forward


def _make_df(n: int = 1000) -> pd.DataFrame:
    """Create a dummy DataFrame with n rows."""
    return pd.DataFrame({"close": range(n), "timestamp": range(n)})


def test_expanding_split_sizes() -> None:
    """Train + test sizes should sum to total rows."""
    df = _make_df(1000)
    splits = expanding_walk_forward(df, train_ratio=0.6)
    assert len(splits) == 1
    s = splits[0]
    assert len(s.train) + len(s.test) == 1000


def test_expanding_train_ratio() -> None:
    """Train set should be ~60% of total."""
    df = _make_df(1000)
    splits = expanding_walk_forward(df, train_ratio=0.6)
    assert len(splits[0].train) == 600


def test_rolling_multiple_folds() -> None:
    """Rolling walk-forward should produce the requested number of folds."""
    df = _make_df(1000)
    splits = rolling_walk_forward(df, n_folds=3)
    assert len(splits) == 3


def test_rolling_no_empty_folds() -> None:
    """No fold should have empty train or test set."""
    df = _make_df(1000)
    splits = rolling_walk_forward(df, n_folds=3)
    for s in splits:
        assert len(s.train) > 0
        assert len(s.test) > 0
