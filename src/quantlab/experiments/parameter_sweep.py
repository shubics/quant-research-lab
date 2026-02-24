"""Parameter sweep (grid search) for a signal with IS / OOS reporting."""

from __future__ import annotations

import itertools
from dataclasses import asdict, fields
from typing import Any

import pandas as pd

from quantlab.engine.backtest import BacktestConfig
from quantlab.engine.walk_forward import expanding_walk_forward
from quantlab.experiments.run_one import run_one
from quantlab.signals.base import Signal


def parameter_sweep(
    df: pd.DataFrame,
    signal_cls: type[Signal],
    param_grid: dict[str, list[Any]],
    config: BacktestConfig | None = None,
    walk_forward: bool = True,
    train_ratio: float = 0.6,
) -> pd.DataFrame:
    """Grid search over signal parameters with optional walk-forward split.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    signal_cls : type[Signal]
        Signal class (not instance).
    param_grid : dict[str, list[Any]]
        Mapping of parameter names to lists of values.
    config : BacktestConfig | None
        Shared backtest configuration.
    walk_forward : bool
        If True, report both IS (train) and OOS (test) metrics.
    train_ratio : float
        Fraction used for training if walk_forward is True.

    Returns
    -------
    pd.DataFrame
        One row per parameter combination with metrics.
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    rows: list[dict] = []

    for combo in itertools.product(*values):
        params_dict = dict(zip(keys, combo))

        # Build the params dataclass
        # Find the Params class from signal_cls __init__ signature
        sig_instance = _build_signal(signal_cls, params_dict)

        if walk_forward:
            splits = expanding_walk_forward(df, train_ratio)
            for split in splits:
                # IS (train)
                sig_instance.fit(split.train)
                res_is = run_one(split.train, sig_instance, config)
                # OOS (test)
                res_oos = run_one(split.test, sig_instance, config)

                row: dict[str, Any] = {**params_dict}
                for k, v in asdict(res_is.metrics).items():
                    row[f"is_{k}"] = v
                for k, v in asdict(res_oos.metrics).items():
                    row[f"oos_{k}"] = v
                row["fold"] = split.fold
                rows.append(row)
        else:
            sig_instance.fit(df)
            res = run_one(df, sig_instance, config)
            row = {**params_dict, **asdict(res.metrics)}
            rows.append(row)

    return pd.DataFrame(rows)


def _build_signal(signal_cls: type[Signal], params_dict: dict[str, Any]) -> Signal:
    """Instantiate a Signal, injecting params into its Params dataclass."""
    import inspect

    sig = inspect.signature(signal_cls.__init__)
    params_param = None

    for pname, p in sig.parameters.items():
        if pname == "self":
            continue
        if p.annotation and "Params" in str(p.annotation):
            params_param = pname
            break

    if params_param is not None:
        # Find the Params class
        module = inspect.getmodule(signal_cls)
        params_classes = [
            v
            for k, v in vars(module).items()
            if k.endswith("Params") and hasattr(v, "__dataclass_fields__")
        ]
        if params_classes:
            params_cls = params_classes[0]
            valid_fields = {f.name for f in fields(params_cls)}
            filtered = {k: v for k, v in params_dict.items() if k in valid_fields}
            params_obj = params_cls(**filtered)
            return signal_cls(params=params_obj)

    return signal_cls()
