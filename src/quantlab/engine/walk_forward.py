"""Walk-forward validation splits."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantlab.config import WF_TRAIN_RATIO


@dataclass
class WalkForwardSplit:
    """A single train / test split."""

    train: pd.DataFrame
    test: pd.DataFrame
    fold: int


def expanding_walk_forward(
    df: pd.DataFrame,
    train_ratio: float = WF_TRAIN_RATIO,
) -> list[WalkForwardSplit]:
    """Simple single-fold expanding-window walk-forward split.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset (must be sorted by time).
    train_ratio : float
        Fraction of data for training.

    Returns
    -------
    list[WalkForwardSplit]
        Single split (can extend to rolling folds later).
    """
    n = len(df)
    split_idx = int(n * train_ratio)
    return [
        WalkForwardSplit(
            train=df.iloc[:split_idx].reset_index(drop=True),
            test=df.iloc[split_idx:].reset_index(drop=True),
            fold=0,
        )
    ]


def rolling_walk_forward(
    df: pd.DataFrame,
    n_folds: int = 3,
    train_ratio: float = WF_TRAIN_RATIO,
) -> list[WalkForwardSplit]:
    """Rolling-window walk-forward with *n_folds* folds.

    Each fold uses ``train_ratio`` of the remaining data for training
    and the rest for testing, stepping forward by one fold each time.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    n_folds : int
        Number of rolling folds.
    train_ratio : float
        Fraction of each window used for training.

    Returns
    -------
    list[WalkForwardSplit]
    """
    n = len(df)
    fold_size = n // (n_folds + 1)  # overlap step
    splits: list[WalkForwardSplit] = []

    for i in range(n_folds):
        start = i * fold_size
        end = start + 2 * fold_size
        if end > n:
            end = n
        window = df.iloc[start:end]
        split_idx = int(len(window) * train_ratio)
        splits.append(
            WalkForwardSplit(
                train=window.iloc[:split_idx].reset_index(drop=True),
                test=window.iloc[split_idx:].reset_index(drop=True),
                fold=i,
            )
        )

    return splits
