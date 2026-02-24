"""Global configuration constants."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))

# ── Backtest defaults ────────────────────────────────────────────────────────
DEFAULT_COST_BPS: float = 10.0  # 10 bps round-trip
DEFAULT_SLIPPAGE_BPS: float = 5.0
DEFAULT_LEVERAGE: float = 1.0
MAX_LEVERAGE: float = 5.0
DEFAULT_VOL_TARGET: float | None = None  # None = no vol-targeting

# ── Walk-forward ─────────────────────────────────────────────────────────────
WF_TRAIN_RATIO: float = 0.6

# ── Data ─────────────────────────────────────────────────────────────────────
DEFAULT_FREQ: str = "1h"
HOURS_PER_YEAR: int = 8760
