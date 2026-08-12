"""
Markowitz mean-variance benchmark and equal-weight baseline.

Uses PyPortfolioOpt (``pypfopt``) for mean-variance optimisation:
  - :func:`markowitz_weights` – max-Sharpe weights from a returns window
  - :func:`markowitz_backtest` – rolling rebalance backtest
  - :func:`equal_weight_backtest` – equal-weight reference portfolio

PyPortfolioOpt confirmed available via Context7.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from pypfopt import expected_returns, risk_models
from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt.risk_models import CovarianceShrinkage

logger = logging.getLogger(__name__)

# Minimum number of active assets required before attempting optimisation.
_MIN_ASSETS_FOR_OPTIMISATION = 5


# ---------------------------------------------------------------------------
# markowitz_weights
# ---------------------------------------------------------------------------

def markowitz_weights(
    returns_window: pd.DataFrame,
    risk_free_rate: float = 0.0,
    weight_bounds: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """
    Compute long-only maximum-Sharpe portfolio weights from trailing returns.

    The expected-return vector is annualised by multiplying daily means by
    252.  The covariance matrix is estimated via Ledoit-Wolf shrinkage
    (annualised).

    Parameters
    ----------
    returns_window : pd.DataFrame
        Daily simple returns; rows = dates, columns = tickers.
    risk_free_rate : float
        Annual risk-free rate used in the Sharpe-ratio objective (default
        0.0, appropriate for crypto comparisons).
    weight_bounds : tuple of float, optional
        ``(min_weight, max_weight)`` per asset.  If ``None`` (default) the
        cap is set to ``min(0.30, 3/N)`` where N = number of assets, which
        prevents extreme concentration while remaining long-only.

    Returns
    -------
    dict
        Mapping of ticker → portfolio weight.  Weights sum to 1.

    Notes
    -----
    Falls back to ``min_volatility`` if ``max_sharpe`` fails (e.g. when all
    expected returns are negative), and then to equal weights if both fail.
    Per-asset weight cap prevents degenerate all-in-one-asset solutions that
    are common with high-vol crypto assets under short estimation windows.
    """
    tickers = returns_window.columns.tolist()
    n = len(tickers)

    # --- Fallback helper ---
    def _equal_weight() -> Dict[str, float]:
        w = 1.0 / n if n > 0 else 0.0
        return {t: w for t in tickers}

    if n < _MIN_ASSETS_FOR_OPTIMISATION:
        logger.warning(
            "markowitz_weights: only %d assets (<5); returning equal weights.", n
        )
        return _equal_weight()

    if len(returns_window) < 2:
        logger.warning(
            "markowitz_weights: too few observations (%d); returning equal weights.",
            len(returns_window),
        )
        return _equal_weight()

    # Per-asset weight cap: prevents extreme concentration in high-vol assets.
    # cap = min(30%, 3/N) so that at least 3 positions always share the weight.
    if weight_bounds is None:
        cap = min(0.30, 3.0 / n)
        weight_bounds = (0.0, cap)

    try:
        # Annualised expected returns
        mu = expected_returns.mean_historical_return(
            returns_window, returns_data=True, frequency=252
        )
        # Annualised covariance (Ledoit-Wolf shrinkage)
        S = CovarianceShrinkage(
            returns_window, returns_data=True, frequency=252
        ).ledoit_wolf()

        ef = EfficientFrontier(mu, S, weight_bounds=weight_bounds)
        try:
            ef.max_sharpe(risk_free_rate=risk_free_rate)
        except Exception as sharpe_exc:
            # max_sharpe can fail when all mu <= rf; fall back to min_volatility
            logger.debug(
                "markowitz_weights: max_sharpe failed (%s); trying min_volatility.",
                sharpe_exc,
            )
            ef = EfficientFrontier(mu, S, weight_bounds=weight_bounds)
            ef.min_volatility()

        weights = ef.clean_weights()
        return dict(weights)

    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "markowitz_weights: optimisation failed (%s); returning equal weights.", exc
        )
        return _equal_weight()


# ---------------------------------------------------------------------------
# markowitz_backtest
# ---------------------------------------------------------------------------

def markowitz_backtest(
    returns: pd.DataFrame,
    estimation_window: int = 60,
    rebalance_freq: int = 1,
    transaction_cost: float = 0.001,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """
    Run a rolling Markowitz (max-Sharpe) backtest.

    Parameters
    ----------
    returns : pd.DataFrame, shape (T, N)
        Full daily simple returns; rows = dates, columns = tickers.
    estimation_window : int
        Number of trailing calendar days used to estimate ``mu`` and
        ``Sigma`` (default 60).
    rebalance_freq : int
        Portfolio is rebalanced every ``rebalance_freq`` days (default 1 =
        daily).
    transaction_cost : float
        One-way transaction cost as a fraction of turnover (default 0.001 =
        10 bps).
    risk_free_rate : float
        Annual risk-free rate passed to the Sharpe objective (default 0.0).

    Returns
    -------
    pd.Series
        Daily net portfolio returns, indexed by date.  The series begins at
        date index ``estimation_window``.

    Notes
    -----
    Transaction costs are computed as ``tc = transaction_cost × |Δw|₁``,
    where ``|Δw|₁`` is the L1 (turnover) norm of the weight change.
    """
    tickers = returns.columns.tolist()
    N = len(tickers)
    dates = returns.index
    T = len(dates)

    port_returns: list[float] = []
    port_dates: list = []

    prev_weights = np.zeros(N)
    current_weights = np.zeros(N)
    days_since_rebalance = rebalance_freq  # trigger rebalance on the first day

    for t in range(estimation_window, T):
        rebalanced = False
        if days_since_rebalance >= rebalance_freq:
            # Estimation window
            window = returns.iloc[t - estimation_window : t]

            # Drop columns with insufficient data
            valid_cols = window.columns[window.notna().all(axis=0)]
            window_valid = window[valid_cols].dropna()

            if len(valid_cols) < _MIN_ASSETS_FOR_OPTIMISATION:
                # Equal weight over all valid columns
                new_w_dict = {c: 1.0 / max(len(valid_cols), 1) for c in valid_cols}
            else:
                new_w_dict = markowitz_weights(
                    window_valid,
                    risk_free_rate=risk_free_rate,
                )

            # Map back to the full ticker universe (missing tickers get 0)
            new_weights = np.array(
                [new_w_dict.get(t_, 0.0) for t_ in tickers], dtype=float
            )
            total = new_weights.sum()
            if total > 0:
                new_weights = new_weights / total
            else:
                new_weights = np.ones(N) / N

            current_weights = new_weights.copy()
            days_since_rebalance = 0
            rebalanced = True

        # Realised return on date t
        asset_rets = returns.iloc[t].values.astype(float)
        np.nan_to_num(asset_rets, nan=0.0, copy=False)

        gross_ret = float(np.dot(current_weights, asset_rets))

        # Transaction cost only on rebalance days
        if rebalanced:
            turnover = float(np.abs(current_weights - prev_weights).sum())
            tc = transaction_cost * turnover
            prev_weights = current_weights.copy()
        else:
            tc = 0.0

        net_ret = gross_ret - tc
        port_returns.append(net_ret)
        port_dates.append(dates[t])

        days_since_rebalance += 1

    return pd.Series(port_returns, index=port_dates, name="markowitz_return")


# ---------------------------------------------------------------------------
# equal_weight_backtest
# ---------------------------------------------------------------------------

def equal_weight_backtest(
    returns: pd.DataFrame,
    transaction_cost: float = 0.001,
    active_mask: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """
    Equal-weight benchmark portfolio.

    At each date the portfolio holds an equal fraction of each *active* asset.
    When the set of active assets changes, turnover-based transaction costs
    are applied.

    Parameters
    ----------
    returns : pd.DataFrame, shape (T, N)
        Daily simple returns; rows = dates, columns = tickers.
    transaction_cost : float
        One-way transaction cost as a fraction of turnover (default 0.001).
    active_mask : pd.DataFrame of bool, shape (T, N), optional
        Indicates which assets are tradeable at each date.  If ``None``,
        all assets are considered active throughout.

    Returns
    -------
    pd.Series
        Daily net portfolio returns indexed by date.
    """
    tickers = returns.columns.tolist()
    N = len(tickers)
    dates = returns.index

    prev_weights = np.zeros(N)
    port_returns: list[float] = []

    for date in dates:
        # Determine active set
        if active_mask is not None and date in active_mask.index:
            mask = active_mask.loc[date].values.astype(bool)
        else:
            mask = np.ones(N, dtype=bool)

        n_active = int(mask.sum())
        if n_active == 0:
            current_weights = np.zeros(N)
        else:
            current_weights = mask.astype(float) / n_active

        # Realised return
        asset_rets = returns.loc[date].values.astype(float)
        np.nan_to_num(asset_rets, nan=0.0, copy=False)

        gross_ret = float(np.dot(current_weights, asset_rets))

        # Transaction cost from turnover
        turnover = float(np.abs(current_weights - prev_weights).sum())
        tc = transaction_cost * turnover
        net_ret = gross_ret - tc

        port_returns.append(net_ret)
        prev_weights = current_weights.copy()

    return pd.Series(port_returns, index=dates, name="equal_weight_return")
