"""Pytest configuration: ensure src/ is importable."""

from __future__ import annotations

import sys
from pathlib import Path

# Add src/ to sys.path so all tests can import quantlab
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
