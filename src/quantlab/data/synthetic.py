"""Synthetic OHLCV data generator.

Generates a realistic-looking price series with:
- log-normal random walk with drift (trend component)
- sinusoidal seasonality
- regime-switching volatility
- mean-reversion episodes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.utils.seeds import set_global_seed


@dataclass
class SyntheticConfig:
    """Parameters for synthetic data generation."""

    n_bars: int = 8760  # 365 days × 24 hours
    freq_hours: int = 1
    start_price: float = 30_000.0
    drift_annual: float = 0.30  # 30 % annual drift
    base_vol_annual: float = 0.60  # 60 % annual vol
    sin_amplitude: float = 0.02  # 2 % amplitude of sinusoidal component
    sin_period_bars: int = 168  # 1-week cycle
    regime_switch_bar: int = 4380  # halfway: switch to high-vol regime
    high_vol_multiplier: float = 2.0
    mean_rev_start: int = 6570  # 75 %: mean-reversion zone
    mean_rev_end: int = 7665  # 87.5 %
    mean_rev_strength: float = 0.005
    seed: int | None = None
    ohlcv_noise: float = 0.002  # noise for generating O/H/L from close


def generate_synthetic_ohlcv(cfg: SyntheticConfig | None = None) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns: timestamp, open, high, low, close, volume
    """
    cfg = cfg or SyntheticConfig()
    set_global_seed(cfg.seed)

    n = cfg.n_bars
    dt = cfg.freq_hours / 8760  # fraction of a year per bar

    # ── Build log-return series ──────────────────────────────────────────────
    vol = np.full(n, cfg.base_vol_annual)
    vol[cfg.regime_switch_bar :] *= cfg.high_vol_multiplier  # regime switch

    noise = np.random.randn(n) * vol * np.sqrt(dt)
    drift = (cfg.drift_annual - 0.5 * vol**2) * dt

    log_returns = drift + noise

    # ── Mean-reversion overlay ───────────────────────────────────────────────
    # In the mean-reversion window, pull returns toward zero
    cumulative = np.cumsum(log_returns)
    for i in range(cfg.mean_rev_start, min(cfg.mean_rev_end, n)):
        deviation = cumulative[i] - np.mean(cumulative[max(0, i - 168) : i])
        log_returns[i] -= cfg.mean_rev_strength * deviation

    # ── Sinusoidal component ─────────────────────────────────────────────────
    t = np.arange(n)
    sin_component = cfg.sin_amplitude * np.sin(2 * np.pi * t / cfg.sin_period_bars) * np.sqrt(dt)
    log_returns += sin_component

    # ── Price series ─────────────────────────────────────────────────────────
    log_prices = np.log(cfg.start_price) + np.cumsum(log_returns)
    close = np.exp(log_prices)

    # ── Derive O/H/L from close ──────────────────────────────────────────────
    noise_ohlcv = np.abs(np.random.randn(n)) * cfg.ohlcv_noise
    high = close * (1 + noise_ohlcv)
    low = close * (1 - noise_ohlcv)
    open_ = np.roll(close, 1)
    open_[0] = cfg.start_price

    # Ensure high >= max(open, close) and low <= min(open, close)
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))

    # ── Volume (synthetic) ───────────────────────────────────────────────────
    base_volume = 100 + 50 * np.abs(np.random.randn(n))
    volume = base_volume * (1 + 2 * np.abs(log_returns / np.std(log_returns)))

    # ── Timestamps ───────────────────────────────────────────────────────────
    timestamps = pd.date_range(
        start="2025-01-01", periods=n, freq=f"{cfg.freq_hours}h", tz="UTC"
    )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(open_, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
            "volume": np.round(volume, 2),
        }
    )
    return df


def write_synthetic_csv(
    path: str | Path,
    cfg: SyntheticConfig | None = None,
) -> Path:
    """Generate synthetic data and write to CSV.

    Returns the resolved path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_ohlcv(cfg)
    df.to_csv(path, index=False)
    return path
