"""Tests for DataLoader: timestamp parsing and duplicate removal."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from quantlab.data.loader import DataLoader


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Create a small CSV with duplicates and nulls."""
    data = (
        "timestamp,open,high,low,close,volume\n"
        "2025-01-01T00:00:00Z,100,105,95,102,50\n"
        "2025-01-01T01:00:00Z,102,106,100,104,60\n"
        "2025-01-01T01:00:00Z,102,106,100,104,60\n"  # duplicate
        "2025-01-01T02:00:00Z,104,108,102,106,70\n"
        ",104,108,102,,70\n"  # null timestamp & close
    )
    path = tmp_path / "test.csv"
    path.write_text(data)
    return path


def test_loader_parses_timestamps(sample_csv: Path) -> None:
    """Timestamps should be parsed as datetime64[ns, UTC]."""
    df = DataLoader(sample_csv).load()
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_loader_removes_duplicates(sample_csv: Path) -> None:
    """Duplicate timestamps should be removed (keep first)."""
    df = DataLoader(sample_csv).load()
    assert df["timestamp"].duplicated().sum() == 0


def test_loader_removes_nulls(sample_csv: Path) -> None:
    """Rows with null timestamp or close should be dropped."""
    df = DataLoader(sample_csv).load()
    assert df["timestamp"].isna().sum() == 0
    assert df["close"].isna().sum() == 0


def test_loader_sorted(sample_csv: Path) -> None:
    """Output should be sorted by timestamp."""
    df = DataLoader(sample_csv).load()
    assert (df["timestamp"].diff().dropna() >= pd.Timedelta(0)).all()


def test_loader_expected_length(sample_csv: Path) -> None:
    """After cleaning, should have 3 unique, non-null rows."""
    df = DataLoader(sample_csv).load()
    assert len(df) == 3
