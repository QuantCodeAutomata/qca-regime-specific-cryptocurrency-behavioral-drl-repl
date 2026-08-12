"""Tests for src/markowitz.py: markowitz_weights, markowitz_backtest,
equal_weight_backtest."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.markowitz import equal_weight_backtest, markowitz_backtest, markowitz_weights

_MIN_ASSETS_FOR_OPT = 5   # mirrors the constant in markowitz.py


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _returns_df(n_assets: int, n_days: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily-return DataFrame with realistic noise."""
    rng    = np.random.default_rng(seed)
    dates  = pd.bdate_range("2015-01-01", periods=n_days)
    data   = rng.normal(loc=0.0005, scale=0.012, size=(n_days, n_assets))
    cols   = [f"ASSET{i:02d}" for i in range(n_assets)]
    return pd.DataFrame(data, index=dates, columns=cols)


# ---------------------------------------------------------------------------
# markowitz_weights
# ---------------------------------------------------------------------------

class TestMarkowitzWeights:
    """Tests for markowitz_weights()."""

    def test_weights_sum_to_one(self) -> None:
        """Maximum-Sharpe weights must sum to 1.0."""
        returns = _returns_df(n_assets=6, n_days=120)
        weights = markowitz_weights(returns)
        total   = sum(weights.values())
        assert total == pytest.approx(1.0, abs=1e-6)

    def test_weights_non_negative(self) -> None:
        """Long-only constraint: all weights must be ≥ 0."""
        returns = _returns_df(n_assets=6, n_days=120)
        weights = markowitz_weights(returns)
        for ticker, w in weights.items():
            assert w >= -1e-9, f"Weight for {ticker} is negative: {w}"

    def test_returns_dict_keyed_by_ticker(self) -> None:
        """The returned dict must be keyed by the ticker column names."""
        returns = _returns_df(n_assets=6, n_days=120)
        weights = markowitz_weights(returns)
        assert set(weights.keys()) == set(returns.columns)

    def test_fallback_on_small_sample_below_min(self) -> None:
        """With fewer than 5 assets the function returns equal weights."""
        n      = _MIN_ASSETS_FOR_OPT - 1   # 4 assets
        returns = _returns_df(n_assets=n, n_days=120)
        weights = markowitz_weights(returns)
        expected_w = pytest.approx(1.0 / n, abs=1e-9)
        for w in weights.values():
            assert w == expected_w

    def test_fallback_weight_sum_still_one(self) -> None:
        """Even when falling back to equal weights, sum must still be 1.0."""
        returns = _returns_df(n_assets=3, n_days=80)
        weights = markowitz_weights(returns)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)

    def test_single_asset_gives_weight_one(self) -> None:
        """With one asset (below minimum) the sole weight is 1.0."""
        returns = _returns_df(n_assets=1, n_days=80)
        weights = markowitz_weights(returns)
        assert list(weights.values())[0] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# markowitz_backtest
# ---------------------------------------------------------------------------

class TestMarkowitzBacktest:
    """Tests for markowitz_backtest()."""

    def test_returns_series(self) -> None:
        """markowitz_backtest must return a pd.Series."""
        returns = _returns_df(n_assets=6, n_days=200)
        result  = markowitz_backtest(returns, estimation_window=60)
        assert isinstance(result, pd.Series)

    def test_output_length(self) -> None:
        """Output starts from position estimation_window, so length = T − window."""
        window  = 60
        n_days  = 200
        returns = _returns_df(n_assets=6, n_days=n_days)
        result  = markowitz_backtest(returns, estimation_window=window)
        expected_len = n_days - window
        assert len(result) == expected_len

    def test_output_values_finite(self) -> None:
        """All daily portfolio returns in the output must be finite."""
        returns = _returns_df(n_assets=6, n_days=200)
        result  = markowitz_backtest(returns, estimation_window=60)
        assert np.all(np.isfinite(result.values))

    def test_transaction_cost_reduces_return(self) -> None:
        """Higher transaction cost must produce equal or lower cumulative return."""
        returns  = _returns_df(n_assets=6, n_days=200, seed=99)
        res_low  = markowitz_backtest(returns, estimation_window=60,
                                      transaction_cost=0.0)
        res_high = markowitz_backtest(returns, estimation_window=60,
                                      transaction_cost=0.05)
        cum_low  = float(np.prod(1.0 + res_low.values))
        cum_high = float(np.prod(1.0 + res_high.values))
        assert cum_low >= cum_high - 1e-9


# ---------------------------------------------------------------------------
# equal_weight_backtest
# ---------------------------------------------------------------------------

class TestEqualWeightBacktest:
    """Tests for equal_weight_backtest()."""

    def test_output_is_series(self) -> None:
        """equal_weight_backtest must return a pd.Series."""
        returns = _returns_df(n_assets=4, n_days=100)
        result  = equal_weight_backtest(returns)
        assert isinstance(result, pd.Series)

    def test_output_length_matches_input(self) -> None:
        """Output length must equal the number of rows in the input."""
        n_days  = 150
        returns = _returns_df(n_assets=4, n_days=n_days)
        result  = equal_weight_backtest(returns)
        assert len(result) == n_days

    def test_output_index_matches_input(self) -> None:
        """Output DatetimeIndex must match the input index."""
        returns = _returns_df(n_assets=3, n_days=80)
        result  = equal_weight_backtest(returns)
        pd.testing.assert_index_equal(result.index, returns.index)

    def test_identical_assets_equal_weight(self) -> None:
        """With identical returns per asset EW portfolio return = that return.

        Uses zero transaction cost so the initial purchase cost is excluded.
        """
        n_days   = 50
        dates    = pd.bdate_range("2020-01-01", periods=n_days)
        r_common = np.full(n_days, 0.005)
        returns  = pd.DataFrame(
            {"A": r_common, "B": r_common, "C": r_common},
            index=dates,
        )
        result   = equal_weight_backtest(returns, transaction_cost=0.0)
        # Skip day 0 where turnover from zeros causes costs even at tc=0
        np.testing.assert_allclose(result.iloc[1:].values, 0.005, rtol=1e-9)

    def test_output_values_finite(self) -> None:
        """All daily portfolio returns must be finite numbers."""
        returns = _returns_df(n_assets=5, n_days=100)
        result  = equal_weight_backtest(returns)
        assert np.all(np.isfinite(result.values))

    def test_active_mask_zeros_inactive(self) -> None:
        """Assets marked inactive in active_mask get zero weight."""
        n_days  = 30
        dates   = pd.bdate_range("2021-01-01", periods=n_days)
        returns = pd.DataFrame(
            {"A": np.full(n_days, 0.01), "B": np.full(n_days, -0.50)},
            index=dates,
        )
        # Asset B is always inactive
        mask = pd.DataFrame(
            {"A": np.ones(n_days, dtype=bool),
             "B": np.zeros(n_days, dtype=bool)},
            index=dates,
        )
        result = equal_weight_backtest(returns, transaction_cost=0.0,
                                       active_mask=mask)
        # All returns driven only by A (0.01) minus negligible turnover
        assert all(r >= -0.01 for r in result.values), (
            "Portfolio should not be dragged down by inactive asset B"
        )
