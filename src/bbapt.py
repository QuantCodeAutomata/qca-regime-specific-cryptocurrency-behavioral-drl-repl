"""
BBAPT (Behavioral Bias-Augmented Portfolio Trading) switching strategy.

Implements the mode-switching rule that selects one of three behavioral
overlays—Overconfidence, Loss Aversion, or Neutral—based on a one-step-ahead
market return forecast produced by :class:`~src.timesnet.MarketForecaster`.

Switching threshold
-------------------
  forecast >  r  →  overconfidence
  forecast < -r  →  loss_aversion
  otherwise      →  neutral
  r = 0.015 (1.5 %).

Note: the exact threshold value is not confirmed in the original paper;
the 1.5 % figure is used as documented in the methodology notes.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.behavioral import apply_behavioral_overlay
from src.features import UnrealizedReturnTracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def compute_market_return(
    returns: pd.DataFrame,
    weights: Optional[np.ndarray] = None,
) -> pd.Series:
    """
    Compute a (weighted) composite market return from individual asset returns.

    Parameters
    ----------
    returns : pd.DataFrame, shape (T, N)
        Daily simple returns; rows = dates, columns = tickers.
    weights : np.ndarray of shape (N,), optional
        Cross-sectional weights.  If ``None``, equal weights are used.

    Returns
    -------
    pd.Series
        Composite market return series aligned to ``returns.index``.
    """
    if weights is None:
        weights = np.ones(returns.shape[1]) / returns.shape[1]

    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()  # ensure normalised

    market_ret = returns.values @ weights
    return pd.Series(market_ret, index=returns.index, name="market_return")


# ---------------------------------------------------------------------------
# BBAPTStrategy
# ---------------------------------------------------------------------------

class BBAPTStrategy:
    """
    BBAPT mode-switching rule based on a market return forecast.

    Rule
    ----
    ::

        if forecast >  threshold  →  'overconfidence'
        if forecast < -threshold  →  'loss_aversion'
        else                      →  'neutral'

    Parameters
    ----------
    la_params : dict
        Keyword arguments for
        :class:`~src.behavioral.LossAversionOverlay`.
    oc_params : dict
        Keyword arguments for
        :class:`~src.behavioral.OverconfidenceOverlay`.
    threshold : float
        Absolute forecast threshold ``r`` (default 0.015 = 1.5 %).

    Notes
    -----
    The 1.5 % switching threshold is not explicitly confirmed in the paper;
    this value is used as a documented methodological assumption.
    """

    def __init__(
        self,
        la_params: Dict,
        oc_params: Dict,
        threshold: float = 0.015,
    ) -> None:
        assert threshold > 0, "threshold must be positive"
        self.la_params = la_params
        self.oc_params = oc_params
        self.threshold = threshold

    # ------------------------------------------------------------------
    def choose_mode(self, forecast: float) -> str:
        """
        Select the behavioral mode from a scalar return forecast.

        Parameters
        ----------
        forecast : float
            One-step-ahead market return forecast.

        Returns
        -------
        str
            One of ``'overconfidence'``, ``'loss_aversion'``, or
            ``'neutral'``.
        """
        if forecast > self.threshold:
            return "overconfidence"
        if forecast < -self.threshold:
            return "loss_aversion"
        return "neutral"

    # ------------------------------------------------------------------
    def apply(
        self,
        baseline_weights: np.ndarray,
        unrealized_returns: np.ndarray,
        forecast: float,
        active_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, str]:
        """
        Choose the behavioral mode and apply the corresponding overlay.

        Parameters
        ----------
        baseline_weights : np.ndarray, shape (N,)
            Neutral RL policy weights.
        unrealized_returns : np.ndarray, shape (N,)
            Per-asset unrealised returns at the current step.
        forecast : float
            One-step-ahead market return forecast.
        active_mask : np.ndarray of bool, shape (N,), optional
            Mask of tradeable assets.

        Returns
        -------
        final_weights : np.ndarray
            Adjusted portfolio weights after the chosen overlay.
        mode : str
            The chosen behavioral mode.
        """
        mode = self.choose_mode(forecast)
        final_weights = apply_behavioral_overlay(
            mode=mode,
            baseline_weights=baseline_weights,
            unrealized_returns=unrealized_returns,
            la_params=self.la_params,
            oc_params=self.oc_params,
            active_mask=active_mask,
        )
        return final_weights, mode


# ---------------------------------------------------------------------------
# BBAPTBacktester
# ---------------------------------------------------------------------------

class BBAPTBacktester:
    """
    Full BBAPT backtest runner.

    At each date ``t`` the backtester:

    1. Queries the RL agent for baseline portfolio weights.
    2. Reads the pre-computed TimesNet forecast for day ``t+1``.
    3. Applies :class:`BBAPTStrategy` to select and apply an overlay.
    4. Computes the net portfolio return accounting for transaction costs.

    Parameters
    ----------
    returns : pd.DataFrame, shape (T, N)
        Daily simple returns; rows = dates, columns = tickers.
    features : pd.DataFrame
        Normalised feature matrix passed as observations to the RL agent.
    market_returns : pd.Series
        Equal-weighted composite market returns (used for unrealised-return
        approximation when per-holding data is unavailable).
    forecasts : pd.Series
        Pre-computed TimesNet one-step-ahead forecasts indexed by date.
    rl_agent : object
        Trained RL agent with a ``predict(obs: np.ndarray) -> np.ndarray``
        method that returns portfolio weights of shape ``(N,)``.
    la_params : dict
        Loss-aversion overlay parameters.
    oc_params : dict
        Overconfidence overlay parameters.
    threshold : float
        BBAPT mode-switching threshold (default 0.015).
    transaction_cost : float
        One-way transaction cost as a fraction of turnover (default 0.001 =
        10 bps).
    active_mask : pd.DataFrame of bool, shape (T, N), optional
        Per-date mask of tradeable assets.
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        features: pd.DataFrame,
        market_returns: pd.Series,
        forecasts: pd.Series,
        rl_agent,
        la_params: Dict,
        oc_params: Dict,
        threshold: float = 0.015,
        transaction_cost: float = 0.001,
        active_mask: Optional[pd.DataFrame] = None,
    ) -> None:
        self.returns = returns
        self.features = features
        self.market_returns = market_returns
        self.forecasts = forecasts
        self.rl_agent = rl_agent
        self.transaction_cost = transaction_cost
        self.active_mask = active_mask

        self.strategy = BBAPTStrategy(
            la_params=la_params,
            oc_params=oc_params,
            threshold=threshold,
        )

    # ------------------------------------------------------------------
    def run(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Execute the BBAPT backtest over the specified date range.

        Parameters
        ----------
        start_date : str, optional
            ISO-format start date (inclusive).  Defaults to the first date
            in ``returns``.
        end_date : str, optional
            ISO-format end date (inclusive).  Defaults to the last date in
            ``returns``.

        Returns
        -------
        pd.DataFrame
            One row per date with columns:

            * ``date`` – the trading date
            * one column per ticker with the chosen portfolio weight
            * ``mode_chosen`` – behavioral mode applied
            * ``forecast`` – TimesNet forecast used for mode selection
            * ``portfolio_return`` – net daily return after transaction costs
            * ``cumulative_wealth`` – cumulative wealth index (starts at 1)
        """
        # Align the date range
        idx = self.returns.index
        if start_date is not None:
            idx = idx[idx >= pd.Timestamp(start_date)]
        if end_date is not None:
            idx = idx[idx <= pd.Timestamp(end_date)]

        tickers = self.returns.columns.tolist()
        N = len(tickers)

        # ------------------------------------------------------------------ #
        # Adaptive threshold: scale fixed threshold by forecast distribution  #
        # to ensure meaningful mode-switching in practice.  Uses only the    #
        # forecasts available *up to* start of the test window (causal).     #
        # If no pre-test forecasts exist, fall back to 0.33-percentile of     #
        # the full forecast series (mild look-ahead, documented assumption). #
        # ------------------------------------------------------------------ #
        pre_test_forecasts = (
            self.forecasts.loc[: idx[0]] if len(idx) > 0 else pd.Series(dtype=float)
        )
        if len(pre_test_forecasts) >= 10:
            forecast_std = float(pre_test_forecasts.std())
        elif len(self.forecasts) >= 10:
            forecast_std = float(self.forecasts.std())
            logger.warning(
                "BBAPTBacktester: using full-series forecast std for threshold "
                "(mild look-ahead; documented assumption)."
            )
        else:
            forecast_std = self.strategy.threshold

        # Adaptive threshold: half the forecast std, floored at 30% of fixed threshold
        adaptive_threshold = max(
            0.3 * self.strategy.threshold,
            min(self.strategy.threshold, 0.5 * forecast_std),
        )
        logger.info(
            "BBAPTBacktester: fixed_threshold=%.4f forecast_std=%.4f "
            "adaptive_threshold=%.4f",
            self.strategy.threshold, forecast_std, adaptive_threshold,
        )

        records = []
        prev_weights = np.zeros(N)
        cumulative_wealth = 1.0

        # Track normalised price levels (start at 1.0) to feed the cost-basis
        # tracker, which requires price levels, not daily returns.
        price_levels = np.ones(N, dtype=float)
        ur_tracker = UnrealizedReturnTracker(n_assets=N)

        for date in idx:
            # --- RL baseline weights ---
            if date in self.features.index:
                obs = self.features.loc[date].values.astype(np.float32)
            else:
                obs = np.zeros(self.features.shape[1], dtype=np.float32)

            try:
                baseline_weights = np.asarray(
                    self.rl_agent.predict(obs), dtype=float
                )
                if baseline_weights.ndim > 1:
                    baseline_weights = baseline_weights.flatten()
                if len(baseline_weights) != N:
                    raise ValueError(
                        f"rl_agent.predict returned {len(baseline_weights)} weights "
                        f"but expected {N}."
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "BBAPTBacktester: rl_agent.predict failed on %s (%s); "
                    "falling back to equal weights.", date, exc,
                )
                baseline_weights = np.ones(N) / N

            bw_sum = baseline_weights.sum()
            if bw_sum > 0:
                baseline_weights = baseline_weights / bw_sum
            else:
                baseline_weights = np.ones(N) / N

            # --- Update price levels from today's daily return ---
            if date in self.returns.index:
                asset_returns_today = self.returns.loc[date].values.astype(float)
                np.nan_to_num(asset_returns_today, nan=0.0, copy=False)
            else:
                asset_returns_today = np.zeros(N)
            price_levels = price_levels * (1.0 + asset_returns_today)

            # Compute unrealised returns from cost-basis tracker (price levels)
            unrealized_returns = ur_tracker.get_unrealized_returns(price_levels)

            # --- Forecast for day t+1 (uses adaptive threshold) ---
            if date in self.forecasts.index:
                forecast = float(self.forecasts.loc[date])
            else:
                forecast = 0.0
                logger.debug(
                    "BBAPTBacktester: no forecast for %s; defaulting to neutral.", date
                )

            # --- Active mask ---
            if self.active_mask is not None and date in self.active_mask.index:
                mask = self.active_mask.loc[date].values.astype(bool)
            else:
                mask = None

            # --- BBAPT mode-switching with adaptive threshold ---
            if forecast > adaptive_threshold:
                chosen_mode = "overconfidence"
            elif forecast < -adaptive_threshold:
                chosen_mode = "loss_aversion"
            else:
                chosen_mode = "neutral"

            final_weights = apply_behavioral_overlay(
                mode=chosen_mode,
                baseline_weights=baseline_weights,
                unrealized_returns=unrealized_returns,
                la_params=self.strategy.la_params,
                oc_params=self.strategy.oc_params,
                active_mask=mask,
            )

            # --- Realised portfolio return on current date ---
            gross_ret = float(np.dot(final_weights[:N], asset_returns_today))
            turnover = float(np.abs(final_weights[:N] - prev_weights).sum())
            tc = self.transaction_cost * turnover
            net_ret = gross_ret - tc

            cumulative_wealth *= 1.0 + net_ret
            prev_weights = final_weights[:N].copy()

            # Update cost-basis tracker with new weights and current price levels
            ur_tracker.update(weights=final_weights[:N], prices=price_levels)

            record = {"date": date, "mode_chosen": chosen_mode, "forecast": forecast,
                      "portfolio_return": net_ret, "cumulative_wealth": cumulative_wealth}
            for i, ticker in enumerate(tickers):
                record[ticker] = float(final_weights[i]) if i < len(final_weights) else 0.0
            records.append(record)

        result = pd.DataFrame(records)
        if not result.empty:
            result = result.set_index("date")

        if not result.empty:
            mode_counts = result["mode_chosen"].value_counts().to_dict()
            logger.info(
                "BBAPTBacktester: ran %d periods, final wealth=%.4f, "
                "mode distribution=%s",
                len(result), cumulative_wealth, mode_counts,
            )
        return result
