"""
Feature engineering for portfolio RL states.

All technical indicators are computed per-ticker using the ``ta`` library.
The output is a MultiIndex DataFrame with columns ``(indicator_name, ticker)``.

Indicator list
--------------
rsi, macd, macd_signal, macd_hist, stoch_k, stoch_d, cci, atr, adx,
momentum, roc, bb_pct, ma_ratio, realized_vol
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import ta
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INDICATOR_NAMES: List[str] = [
    "rsi",
    "macd",
    "macd_signal",
    "macd_hist",
    "stoch_k",
    "stoch_d",
    "cci",
    "atr",
    "adx",
    "momentum",
    "roc",
    "bb_pct",
    "ma_ratio",
    "realized_vol",
]


# ---------------------------------------------------------------------------
# Main feature computation
# ---------------------------------------------------------------------------


def compute_indicators(
    ohlcv: pd.DataFrame,
    ticker_cols: List[str],
) -> pd.DataFrame:
    """Compute technical indicators for each ticker.

    Parameters
    ----------
    ohlcv:
        DataFrame with MultiIndex columns ``(field, ticker)`` where *field* ∈
        ``['open', 'high', 'low', 'close', 'volume']``.
    ticker_cols:
        List of ticker symbols to process.

    Returns
    -------
    pd.DataFrame
        MultiIndex columns ``(indicator_name, ticker)`` with the same
        DatetimeIndex as *ohlcv*.  Residual NaN values are filled with 0.
    """
    col_index = pd.MultiIndex.from_product(
        [INDICATOR_NAMES, ticker_cols], names=["indicator", "ticker"]
    )
    result = pd.DataFrame(
        np.nan, index=ohlcv.index, columns=col_index, dtype=float
    )

    for ticker in ticker_cols:
        try:
            close = ohlcv[("close", ticker)].copy()
            high  = ohlcv[("high",  ticker)].copy()
            low   = ohlcv[("low",   ticker)].copy()
            # volume is available in ohlcv but none of our indicators need it

            # -- RSI(14) --------------------------------------------------
            result[("rsi", ticker)] = (
                ta.momentum.RSIIndicator(close, window=14).rsi()
            )

            # -- MACD(12, 26, 9) ------------------------------------------
            macd_obj = ta.trend.MACD(
                close, window_slow=26, window_fast=12, window_sign=9
            )
            result[("macd",        ticker)] = macd_obj.macd()
            result[("macd_signal", ticker)] = macd_obj.macd_signal()
            result[("macd_hist",   ticker)] = macd_obj.macd_diff()   # histogram

            # -- Stochastic %K/%D(14, 3) ----------------------------------
            stoch_obj = ta.momentum.StochasticOscillator(
                high, low, close, window=14, smooth_window=3
            )
            result[("stoch_k", ticker)] = stoch_obj.stoch()
            result[("stoch_d", ticker)] = stoch_obj.stoch_signal()

            # -- CCI(20) --------------------------------------------------
            result[("cci", ticker)] = (
                ta.trend.CCIIndicator(high, low, close, window=20).cci()
            )

            # -- ATR(14) --------------------------------------------------
            result[("atr", ticker)] = (
                ta.volatility.AverageTrueRange(high, low, close, window=14)
                .average_true_range()
            )

            # -- ADX(14) --------------------------------------------------
            result[("adx", ticker)] = (
                ta.trend.ADXIndicator(high, low, close, window=14).adx()
            )

            # -- Momentum(10): close / close.shift(10) - 1 ----------------
            result[("momentum", ticker)] = close / close.shift(10) - 1

            # -- ROC(10): (close - close.shift(10)) / close.shift(10) -----
            result[("roc", ticker)] = (
                (close - close.shift(10)) / close.shift(10)
            )

            # -- Bollinger Band position (period=20) ----------------------
            bb_obj = ta.volatility.BollingerBands(close, window=20, window_dev=2)
            result[("bb_pct", ticker)] = bb_obj.bollinger_pband()

            # -- MA ratio: close / SMA(20) - 1 ----------------------------
            result[("ma_ratio", ticker)] = close / close.rolling(20).mean() - 1

            # -- Realized volatility: annualised rolling std of returns ----
            result[("realized_vol", ticker)] = (
                close.pct_change().rolling(20).std() * np.sqrt(252)
            )

        except Exception as exc:  # noqa: BLE001
            # If a ticker fails, leave its columns as NaN (filled to 0 below)
            import logging
            logging.getLogger(__name__).warning(
                "compute_indicators: failed on ticker %s — %s", ticker, exc
            )

    # Replace inf/-inf first (e.g. momentum/ROC dividing by near-zero price
    # at asset listing), then fill remaining NaN from warm-up windows with 0.
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def standardize_features(
    features_train: pd.DataFrame,
    features_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Z-score normalise features using training-set statistics only.

    Parameters
    ----------
    features_train:
        Indicator DataFrame for the training period.
    features_test:
        Indicator DataFrame for the test period.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(normalised_train, normalised_test)`` clipped to ``[-5, 5]``.
        Statistics are computed from *features_train* exclusively to prevent
        look-ahead bias.
    """
    # Compute column-wise mean; replace any residual inf (e.g. from extreme
    # early-listing prices that slipped through) with 0 so subtraction is safe.
    mu = features_train.mean().replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Replace zero AND NaN std with 1 to avoid division by zero / NaN.
    std = (
        features_train.std()
        .replace([np.inf, -np.inf], np.nan)
        .replace(0.0, 1.0)
        .fillna(1.0)
    )

    train_norm = ((features_train - mu) / std).clip(-5.0, 5.0).fillna(0.0)
    test_norm  = ((features_test  - mu) / std).clip(-5.0, 5.0).fillna(0.0)

    return train_norm, test_norm


# ---------------------------------------------------------------------------
# Unrealised-return tracking
# ---------------------------------------------------------------------------


def compute_unrealized_returns(
    weights: np.ndarray,
    prices: pd.DataFrame,
    tickers: List[str],
) -> np.ndarray:
    """Compute per-asset unrealised return given current portfolio weights.

    This is a convenience wrapper; for sequential use across many time-steps
    prefer :class:`UnrealizedReturnTracker` directly.

    Parameters
    ----------
    weights:
        Current portfolio weights, shape ``(N,)``.
    prices:
        DataFrame with *tickers* as columns and at least one row; the last
        row is used as the current price vector.
    tickers:
        Asset tickers matching the order in *weights*.

    Returns
    -------
    np.ndarray
        Per-asset unrealised returns, shape ``(N,)``.
    """
    tracker = UnrealizedReturnTracker(n_assets=len(tickers))
    current_prices = prices[tickers].iloc[-1].values.astype(float)
    tracker.update(weights, current_prices)
    return tracker.get_unrealized_returns(current_prices)


class UnrealizedReturnTracker:
    """Track weighted-average acquisition price and compute unrealised returns.

    The cost basis for asset *i* is updated only when the portfolio *buys*
    into that asset (i.e. new weight > old weight).  Selling or holding leaves
    the cost basis unchanged.  When a position goes from zero to positive the
    cost basis is reset to the current price.

    Parameters
    ----------
    n_assets:
        Number of assets being tracked.
    """

    def __init__(self, n_assets: int) -> None:
        self._n = n_assets
        # cost_basis == 0 means no position has ever been opened
        self._cost_basis: np.ndarray = np.zeros(n_assets, dtype=float)
        self._weights: np.ndarray    = np.zeros(n_assets, dtype=float)

    def update(self, weights: np.ndarray, prices: np.ndarray) -> None:
        """Update cost basis after a portfolio rebalance.

        Parameters
        ----------
        weights:
            New portfolio weights, shape ``(N,)``.
        prices:
            Current asset prices, shape ``(N,)``.
        """
        weights = np.asarray(weights, dtype=float)
        prices  = np.asarray(prices,  dtype=float)

        for i in range(self._n):
            old_w = self._weights[i]
            new_w = weights[i]

            if old_w == 0.0 and new_w > 0.0:
                # Opening a fresh position — reset cost basis to current price
                self._cost_basis[i] = prices[i]
            elif new_w > old_w:
                # Adding to an existing position — weighted-average cost basis
                if self._cost_basis[i] == 0.0:
                    self._cost_basis[i] = prices[i]
                else:
                    total_old = old_w
                    total_new = new_w - old_w
                    self._cost_basis[i] = (
                        total_old * self._cost_basis[i] + total_new * prices[i]
                    ) / new_w
            # else: selling or holding → cost basis unchanged

        self._weights = weights.copy()

    def get_unrealized_returns(self, prices: np.ndarray) -> np.ndarray:
        """Return per-asset unrealised returns relative to cost basis.

        Parameters
        ----------
        prices:
            Current asset prices, shape ``(N,)``.

        Returns
        -------
        np.ndarray
            ``(price / cost_basis) - 1`` for each asset; 0 where no position
            is held (cost_basis == 0).
        """
        prices = np.asarray(prices, dtype=float)
        # Avoid divide-by-zero by substituting 1.0 as denominator where no position
        # is held; those elements are overridden to 0.0 by np.where below.
        safe_basis = np.where(self._cost_basis > 0.0, self._cost_basis, 1.0)
        ur = np.where(
            self._cost_basis > 0.0,
            prices / safe_basis - 1.0,
            0.0,
        )
        return ur
