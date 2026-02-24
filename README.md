# Quant Research Lab

> **⚠ Disclaimer**: This is research code for educational and experimental purposes.
> It is **not financial advice**. Do not use for live trading without extensive validation.

A modular Python framework for **financial time-series signal extraction** and **scientific backtesting**. Compare momentum, mean-reversion, z-score, derivative-based, and Fourier-fit signals under identical conditions with reproducible results.

---

## Problem Statement

Quantitative trading research requires a disciplined framework to:

1. **Extract signals** from price data using diverse mathematical approaches.
2. **Backtest** each signal under realistic cost assumptions (fees, slippage, funding).
3. **Compare** strategies fairly on the same dataset, same costs, same leverage.
4. **Validate** with walk-forward splitting to distinguish in-sample fit from out-of-sample performance.

This repo provides exactly that — a clean, modular, test-driven codebase.

## Methodology

### Signals Implemented

| Signal | Approach | Key Params |
|--------|----------|------------|
| **Momentum** | Rolling returns → `tanh` scaling | `lookback`, `scale` |
| **Mean Reversion** | `(price − SMA) / σ` → inverted z-score | `lookback`, `zscore_cap` |
| **Z-Score** | Rolling z-score with entry/exit thresholds | `lookback`, `entry_threshold`, `exit_threshold` |
| **Derivative** | Finite differences of `log(price)` + smoothing | `diff_order`, `smooth_window` |
| **Fourier Fit** | Rolling FFT → keep top-N frequencies → slope of reconstruction | `window`, `num_freq` |

### Backtest Engine

- **Vectorised** (not event-driven) for speed and simplicity.
- **Cost model**: fixed fee (bps) + slippage (bps × turnover) + optional funding.
- **Portfolio**: leverage scaling with hard clamp; optional volatility targeting.
- **Metrics**: CAGR, Sharpe, Sortino, Max Drawdown, Calmar, Win Rate, Profit Factor, Turnover, Exposure.

### Walk-Forward Validation

- Expanding window (default 60/40 split).
- Rolling multi-fold option.
- Signals with `fit()` are trained only on the in-sample window.

## Project Structure

```
quant-research-lab/
├── .github/workflows/ci.yml    # GitHub Actions: lint + test
├── .pre-commit-config.yaml     # black, ruff, hooks
├── pyproject.toml               # Poetry config + tool settings
├── data/
│   └── synthetic_BTCUSDT_1h_365d.csv  # Pre-generated synthetic data
├── src/quantlab/
│   ├── config.py               # Global constants
│   ├── utils/                  # Seeds, type aliases
│   ├── data/                   # Loader, synthetic generator
│   ├── engine/                 # Backtest, costs, portfolio, metrics, walk-forward
│   ├── signals/                # Base ABC + 5 signal implementations
│   ├── experiments/            # Run one, compare all, parameter sweep
│   └── reporting/              # Tables (CSV/MD) and plots (matplotlib)
├── tests/                      # 10 test files, 30+ tests
├── scripts/
│   ├── generate_synthetic_data.py
│   └── run_compare.py          # CLI entry point
└── reports/                    # Generated on run (gitignored)
```

## Quickstart

### 1. Install dependencies

```bash
# Option A: Poetry
poetry install

# Option B: pip
pip install numpy pandas scipy matplotlib python-dotenv pytest
```

### 2. Generate synthetic data (already included)

```bash
python3 scripts/generate_synthetic_data.py
```

### 3. Run signal comparison

```bash
# Full-sample backtest
python3 scripts/run_compare.py

# With custom parameters
python3 scripts/run_compare.py --cost-bps 15 --leverage 2

# Walk-forward validation
python3 scripts/run_compare.py --wf

# Custom data
python3 scripts/run_compare.py --data path/to/your/data.csv
```

### 4. Run tests

```bash
python3 -m pytest tests/ -v
```

### 5. Lint

```bash
ruff check src/ tests/
black --check src/ tests/
```

## Experiments

The `scripts/run_compare.py` CLI:

1. Loads the synthetic (or custom) dataset.
2. Runs all 5 signals through the backtest engine.
3. Outputs to `reports/`:
   - `summary.md` — Markdown table of all metrics.
   - `results.csv` — Machine-readable results.
   - `equity_curves.png` — Overlaid equity curves.
   - `drawdowns.png` — Drawdown comparison.
   - `fft_demo.png` — FFT reconstruction demo.

## Limitations

1. **Synthetic data only** by default — real markets have fat tails, news shocks, and microstructure effects not captured here.
2. **Vectorised backtest** — does not model order book, partial fills, or market impact.
3. **No live trading** — this is a research framework, not a trading bot.
4. **Cost model is simplified** — real slippage depends on volume, spread, and order size.
5. **Fourier signal** is inherently look-back and can overfit to specific market regimes.
6. **Single-asset** — no cross-asset correlation or portfolio-level risk management.

## License

MIT — see [LICENSE](LICENSE).
