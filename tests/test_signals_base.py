"""Tests for Signal ABC interface."""

from __future__ import annotations

import pandas as pd
import pytest

from quantlab.signals.base import Signal


def test_cannot_instantiate_base() -> None:
    """Signal is abstract and should not be instantiable directly."""
    with pytest.raises(TypeError):
        Signal()  # type: ignore[abstract]


def test_subclass_must_implement_predict() -> None:
    """A subclass without predict() should raise TypeError."""

    class BadSignal(Signal):
        pass

    with pytest.raises(TypeError):
        BadSignal()  # type: ignore[abstract]


def test_subclass_with_predict_works() -> None:
    """A properly implemented subclass should instantiate fine."""

    class GoodSignal(Signal):
        def predict(self, df: pd.DataFrame) -> pd.Series:
            return pd.Series(0.0, index=df.index)

    sig = GoodSignal()
    df = pd.DataFrame({"close": [1, 2, 3]})
    result = sig.predict(df)
    assert len(result) == 3


def test_default_fit_is_noop() -> None:
    """Default fit() should be a no-op (no error)."""

    class MinSignal(Signal):
        def predict(self, df: pd.DataFrame) -> pd.Series:
            return pd.Series(0.0, index=df.index)

    sig = MinSignal()
    df = pd.DataFrame({"close": [1, 2, 3]})
    sig.fit(df)  # should not raise


def test_default_name() -> None:
    """Default name should be the class name."""

    class MyCustomSignal(Signal):
        def predict(self, df: pd.DataFrame) -> pd.Series:
            return pd.Series(0.0, index=df.index)

    assert MyCustomSignal().name == "MyCustomSignal"
