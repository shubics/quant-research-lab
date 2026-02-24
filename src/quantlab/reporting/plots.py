"""Plotting utilities for backtest results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantlab.engine.backtest import BacktestResult


def plot_equity_curves(
    results: list[BacktestResult],
    path: str | Path,
    figsize: tuple[int, int] = (14, 6),
) -> Path:
    """Plot equity curves for multiple strategies.

    Parameters
    ----------
    results : list[BacktestResult]
        Backtest results to plot.
    path : str | Path
        Output file path.
    figsize : tuple
        Figure size.

    Returns
    -------
    Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    for res in results:
        ax.plot(res.equity_df["equity"].values, label=res.signal_name, linewidth=1.2)

    ax.set_title("Equity Curves", fontsize=14, fontweight="bold")
    ax.set_xlabel("Bar")
    ax.set_ylabel("Equity (starting = 1.0)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_drawdowns(
    results: list[BacktestResult],
    path: str | Path,
    figsize: tuple[int, int] = (14, 5),
) -> Path:
    """Plot drawdown curves for multiple strategies.

    Parameters
    ----------
    results : list[BacktestResult]
        Backtest results.
    path : str | Path
        Output file path.

    Returns
    -------
    Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    for res in results:
        ax.fill_between(
            range(len(res.equity_df)),
            res.equity_df["drawdown"].values,
            alpha=0.3,
            label=res.signal_name,
        )

    ax.set_title("Drawdown", fontsize=14, fontweight="bold")
    ax.set_xlabel("Bar")
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_signal_vs_price(
    close: pd.Series,
    signal: pd.Series,
    signal_name: str,
    path: str | Path,
    figsize: tuple[int, int] = (14, 7),
) -> Path:
    """Two-panel plot: price and signal overlay.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    signal : pd.Series
        Signal series.
    signal_name : str
        Label.
    path : str | Path
        Output path.

    Returns
    -------
    Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    ax1.plot(close.values, color="steelblue", linewidth=0.8)
    ax1.set_ylabel("Close Price")
    ax1.set_title(f"{signal_name}: Price & Signal", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(signal.values, color="crimson", linewidth=0.8, alpha=0.8)
    ax2.axhline(0, color="gray", linewidth=0.5)
    ax2.set_ylabel("Signal [-1, 1]")
    ax2.set_xlabel("Bar")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_fft_demo(
    close: pd.Series,
    path: str | Path,
    window: int = 256,
    num_freq: int = 5,
    figsize: tuple[int, int] = (14, 8),
) -> Path:
    """Demo plot showing FFT reconstruction of a price segment.

    Parameters
    ----------
    close : pd.Series
        Close prices.
    path : str | Path
        Output path.
    window : int
        FFT window size.
    num_freq : int
        Number of frequencies to keep.

    Returns
    -------
    Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    values = close.values[-window:]
    log_price = np.log(values)
    detrended = log_price - log_price.mean()

    hann = np.hanning(window)
    windowed = detrended * hann

    fft_vals = np.fft.rfft(windowed)
    magnitudes = np.abs(fft_vals)

    # Keep top num_freq (skip DC)
    top_indices = np.argsort(magnitudes[1:])[::-1][:num_freq] + 1
    filtered = np.zeros_like(fft_vals)
    filtered[top_indices] = fft_vals[top_indices]
    reconstructed = np.fft.irfft(filtered, n=window)

    fig, axes = plt.subplots(3, 1, figsize=figsize)

    axes[0].plot(log_price, color="steelblue", label="Log Price")
    axes[0].set_title("FFT Reconstruction Demo", fontsize=13, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].stem(
        np.arange(len(magnitudes)),
        magnitudes,
        linefmt="gray",
        markerfmt="o",
        basefmt=" ",
    )
    axes[1].stem(
        top_indices,
        magnitudes[top_indices],
        linefmt="crimson",
        markerfmt="ro",
        basefmt=" ",
    )
    axes[1].set_title("FFT Magnitudes (red = kept)", fontsize=11)
    axes[1].set_xlabel("Frequency bin")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(detrended, color="steelblue", alpha=0.5, label="Detrended")
    axes[2].plot(reconstructed, color="crimson", linewidth=1.5, label="Reconstructed")
    axes[2].set_title("Band-limited Reconstruction", fontsize=11)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
