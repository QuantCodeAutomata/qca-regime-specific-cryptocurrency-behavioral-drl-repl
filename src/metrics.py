"""
Performance metrics for portfolio evaluation.

All metrics are computed from a daily return series (``pd.Series`` of
arithmetic returns).  Maximum draw-down is delegated to ``quantstats``
(``qs.stats.max_drawdown``) which expects a *price* (wealth) series.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd
import quantstats as qs


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    returns: pd.Series,
    ann_factor: int = 252,
) -> Dict[str, float]:
    """Compute a standard set of portfolio performance metrics.

    Parameters
    ----------
    returns:
        Daily arithmetic return series (e.g. ``portfolio_value.pct_change().dropna()``).
    ann_factor:
        Number of periods per year used for annualisation (252 for daily data).

    Returns
    -------
    Dict[str, float]
        Dictionary with keys:

        ``FCR``
            Final Compound Return: ``prod(1 + r) - 1``.
        ``AR``
            Annualised Return (geometric): ``(1 + FCR)^(ann_factor / T) - 1``.
        ``Sharpe``
            Sharpe ratio with risk-free rate = 0:
            ``mean(r) / std(r) * sqrt(ann_factor)``.
        ``Vol``
            Annualised volatility: ``std(r) * sqrt(ann_factor)``.
        ``MDD``
            Maximum draw-down (negative fraction) computed via
            ``quantstats`` on the cumulative wealth curve.
    """
    returns = returns.dropna()
    n = len(returns)

    if n == 0:
        return {"FCR": float("nan"), "AR": float("nan"),
                "Sharpe": float("nan"), "Vol": float("nan"),
                "MDD": float("nan")}

    # Final Compound Return
    fcr = float(np.prod(1.0 + returns.values) - 1.0)

    # Annualised Return (geometric)
    ar = float((1.0 + fcr) ** (ann_factor / n) - 1.0) if n > 0 else float("nan")

    # Sharpe (rf = 0)
    std = float(returns.std(ddof=1))
    sharpe = (
        float(returns.mean() / std * math.sqrt(ann_factor))
        if std > 0.0
        else float("nan")
    )

    # Annualised volatility
    vol = std * math.sqrt(ann_factor)

    # Maximum draw-down via quantstats (requires a *price* series)
    wealth = compute_cumulative_wealth(returns)
    mdd = float(qs.stats.max_drawdown(wealth))

    return {"FCR": fcr, "AR": ar, "Sharpe": sharpe, "Vol": vol, "MDD": mdd}


# ---------------------------------------------------------------------------
# Wealth curve
# ---------------------------------------------------------------------------


def compute_cumulative_wealth(
    returns: pd.Series,
    initial: float = 1.0,
) -> pd.Series:
    """Build a cumulative wealth index from a return series.

    Parameters
    ----------
    returns:
        Daily arithmetic return series.
    initial:
        Starting portfolio value (default 1.0).

    Returns
    -------
    pd.Series
        Cumulative wealth series with the same index as *returns*, starting
        from ``initial * (1 + returns[0])``.
    """
    return initial * (1.0 + returns).cumprod()


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def print_metrics_table(
    metrics_dict: Dict[str, Dict[str, float]],
    title: str = "",
) -> None:
    """Pretty-print a table comparing metrics across multiple strategies.

    Parameters
    ----------
    metrics_dict:
        Mapping of ``strategy_name → metrics_dict`` where each inner dict
        has keys ``FCR, AR, Sharpe, Vol, MDD``.
    title:
        Optional heading printed above the table.
    """
    if title:
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

    keys = ["FCR", "AR", "Sharpe", "Vol", "MDD"]
    strategy_names = list(metrics_dict.keys())

    col_w = max(12, max((len(s) for s in strategy_names), default=12))
    header = f"{'Metric':<10}" + "".join(f"{s:>{col_w}}" for s in strategy_names)
    print(header)
    print("-" * len(header))

    fmt_map = {"FCR": "{:>{w}.4f}", "AR": "{:>{w}.4f}", "Sharpe": "{:>{w}.4f}",
               "Vol": "{:>{w}.4f}", "MDD": "{:>{w}.4f}"}

    for key in keys:
        row = f"{key:<10}"
        for strat in strategy_names:
            val = metrics_dict[strat].get(key, float("nan"))
            row += f"{val:>{col_w}.4f}"
        print(row)

    print()


def save_metrics_to_markdown(
    metrics_dict: Dict[str, Dict[str, float]],
    filepath: str,
    title: str = "",
) -> None:
    """Save a metrics comparison table to a Markdown file.

    Parameters
    ----------
    metrics_dict:
        Mapping of ``strategy_name → metrics_dict``.
    filepath:
        Destination file path (created or overwritten).
    title:
        Optional heading placed at the top of the file.
    """
    strategy_names = list(metrics_dict.keys())
    keys = ["FCR", "AR", "Sharpe", "Vol", "MDD"]

    lines: list[str] = []
    if title:
        lines.append(f"# {title}\n")

    # Header row
    header = "| Metric |" + "".join(f" {s} |" for s in strategy_names)
    separator = "| --- |" + "".join(" --- |" for _ in strategy_names)
    lines.append(header)
    lines.append(separator)

    for key in keys:
        row = f"| {key} |"
        for strat in strategy_names:
            val = metrics_dict[strat].get(key, float("nan"))
            row += f" {val:.4f} |"
        lines.append(row)

    with open(filepath, "w") as fh:
        fh.write("\n".join(lines) + "\n")
