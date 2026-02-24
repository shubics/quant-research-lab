"""CSV / OHLCV data loader with timestamp parsing and cleaning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quantlab.utils.typing import OHLCVFrame


class DataLoader:
    """Load OHLCV (or at minimum ``timestamp, close``) data from CSV.

    Parameters
    ----------
    path : str | Path
        Path to a CSV file.
    timestamp_col : str
        Name of the timestamp column.
    freq : str
        Expected frequency hint (used only for documentation, not resampling).
    """

    def __init__(
        self,
        path: str | Path,
        timestamp_col: str = "timestamp",
        freq: str = "1h",
    ) -> None:
        self.path = Path(path)
        self.timestamp_col = timestamp_col
        self.freq = freq

    def load(self) -> OHLCVFrame:
        """Read, parse timestamps, clean nulls/duplicates, and return sorted frame."""
        df = pd.read_csv(self.path)

        if self.timestamp_col not in df.columns:
            raise ValueError(
                f"Column '{self.timestamp_col}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        # Parse timestamps
        df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col], utc=True)

        # Drop rows where timestamp or close is null
        required = [self.timestamp_col]
        if "close" in df.columns:
            required.append("close")
        df = df.dropna(subset=required)

        # Remove duplicate timestamps (keep first)
        df = df.drop_duplicates(subset=[self.timestamp_col], keep="first")

        # Sort by time
        df = df.sort_values(self.timestamp_col).reset_index(drop=True)

        return df
