#!/usr/bin/env python3
"""Generate the default synthetic dataset and write it to data/."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantlab.data.synthetic import SyntheticConfig, write_synthetic_csv  # noqa: E402


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out = repo_root / "data" / "synthetic_BTCUSDT_1h_365d.csv"
    cfg = SyntheticConfig(seed=42)
    path = write_synthetic_csv(out, cfg)
    print(f"✓ Wrote {path}  ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
