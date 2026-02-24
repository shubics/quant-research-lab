#!/usr/bin/env python3
"""CLI: compare all signals on synthetic data and produce reports/.

Usage
-----
    python scripts/run_compare.py
    python scripts/run_compare.py --data data/my_custom.csv --cost-bps 15 --leverage 2
    python scripts/run_compare.py --wf  # enable walk-forward
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantlab.data.loader import DataLoader  # noqa: E402
from quantlab.engine.backtest import BacktestConfig  # noqa: E402
from quantlab.engine.walk_forward import expanding_walk_forward  # noqa: E402
from quantlab.experiments.compare_signals import compare_signals  # noqa: E402
from quantlab.reporting.plots import (  # noqa: E402
    plot_drawdowns,
    plot_equity_curves,
    plot_fft_demo,
)
from quantlab.reporting.tables import save_csv, save_markdown_report  # noqa: E402
from quantlab.utils.seeds import set_global_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Quant Research Lab – Signal Comparison")
    parser.add_argument(
        "--data",
        default="data/synthetic_BTCUSDT_1h_365d.csv",
        help="Path to OHLCV CSV (default: synthetic data).",
    )
    parser.add_argument("--cost-bps", type=float, default=10.0, help="Round-trip cost in bps.")
    parser.add_argument("--leverage", type=float, default=1.0, help="Leverage multiplier.")
    parser.add_argument("--wf", action="store_true", help="Enable walk-forward validation.")
    args = parser.parse_args()

    set_global_seed()

    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / args.data
    reports_dir = repo_root / "reports"

    print(f"📊 Loading data from {data_path}")
    df = DataLoader(data_path).load()
    print(f"   {len(df)} bars loaded.")

    bt_config = BacktestConfig(
        fee_bps=args.cost_bps,
        slippage_bps=args.cost_bps / 2,
        leverage=args.leverage,
    )

    if args.wf:
        print("🔀 Walk-forward mode enabled (60/40 split).")
        splits = expanding_walk_forward(df)
        split = splits[0]

        print(f"   Train: {len(split.train)} bars | Test: {len(split.test)} bars")
        print("\n── In-Sample Results ─────────────────────────────────")
        results_is, summary_is = compare_signals(split.train, config=bt_config)
        print(summary_is.to_string(index=False))

        print("\n── Out-of-Sample Results ─────────────────────────────")
        results_oos, summary_oos = compare_signals(split.test, config=bt_config)
        print(summary_oos.to_string(index=False))

        # Save OOS as the primary report
        results, summary = results_oos, summary_oos
    else:
        print("▶ Full-sample backtest (no walk-forward).")
        results, summary = compare_signals(df, config=bt_config)
        print(summary.to_string(index=False))

    # ── Save reports ─────────────────────────────────────────────────────────
    save_csv(summary, reports_dir / "results.csv")
    save_markdown_report(summary, reports_dir / "summary.md")
    plot_equity_curves(results, reports_dir / "equity_curves.png")
    plot_drawdowns(results, reports_dir / "drawdowns.png")
    plot_fft_demo(df["close"], reports_dir / "fft_demo.png")

    print(f"\n✅ Reports saved to {reports_dir}/")


if __name__ == "__main__":
    main()
