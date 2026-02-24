"""Reproducibility seed management."""

from __future__ import annotations

import random

import numpy as np

from quantlab.config import RANDOM_SEED


def set_global_seed(seed: int | None = None) -> int:
    """Set numpy and stdlib random seeds for reproducibility.

    Args:
        seed: Seed value.  Falls back to ``RANDOM_SEED`` from config.

    Returns:
        The seed that was applied.
    """
    seed = seed if seed is not None else RANDOM_SEED
    np.random.seed(seed)
    random.seed(seed)
    return seed
