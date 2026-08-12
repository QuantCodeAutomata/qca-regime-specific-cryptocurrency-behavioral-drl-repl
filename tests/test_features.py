"""Tests for src/features.py: compute_indicators, standardize_features,
UnrealizedReturnTracker."""

import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import (
    INDICATOR_NAMES,
    UnrealizedReturnTracker,
    compute_indicators,
    standardize_features,
)

N_INDICATORS = len(INDICATOR_NAMES)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(tickers: List[str], n_days: int = 150, seed: int = 0) -> pd.DataFrame:
    """Create a minimal synthetic OHLCV DataFrame with MultiIndex columns."""
    rng    = np.random.default_rng(seed)
    dates  = pd.bdate_range("2020-01-01", periods=n_days)
    fields = ["open", "high", "low", "close", "volume"]
    col_idx = pd.MultiIndex.from_product([fields, tickers], names=["field", "ticker"])
    df = pd.DataFrame(0.0, index=dates, columns=col_idx)
    df.index.name = "date"

    for ticker in tickers:
        log_r  = rng.normal(0.0002, 0.012, n_days)
        prices = np.exp(np.cumsum(log_r))
        noise  = rng.uniform(0.995, 1.005, n_days)
        df[("close",  ticker)] = prices
        df[("open",   ticker)] = prices * rng.uniform(0.997, 1.003, n_days)
        df[("high",   ticker)] = prices * np.maximum(1.0, noise)
        df[("low",    ticker)] = prices * np.minimum(1.0, noise)
        df[("volume", ticker)] = rng.uniform(1e6, 1e8, n_days)

    return df


# ---------------------------------------------------------------------------
# compute_indicators
# ---------------------------------------------------------------------------

class TestComputeIndicators:
    """Tests for compute_indicators()."""

    def test_output_column_count(self) -> None:
        """Output must have N_INDICATORS × n_tickers columns."""
        tickers = ["AAA", "BBB", "CCC"]
        ohlcv   = _make_ohlcv(tickers)
        out     = compute_indicators(ohlcv, tickers)
        assert out.shape[1] == N_INDICATORS * len(tickers)

    def test_output_has_multiindex_columns(self) -> None:
        """Columns must be a MultiIndex with levels (indicator, ticker)."""
        tickers = ["AAA", "BBB"]
        ohlcv   = _make_ohlcv(tickers)
        out     = compute_indicators(ohlcv, tickers)
        assert isinstance(out.columns, pd.MultiIndex)
        assert out.columns.names == ["indicator", "ticker"]

    def test_output_same_date_range(self) -> None:
        """Output index must match the input OHLCV index."""
        tickers = ["XXX"]
        ohlcv   = _make_ohlcv(tickers, n_days=100)
        out     = compute_indicators(ohlcv, tickers)
        pd.testing.assert_index_equal(out.index, ohlcv.index)

    def test_no_nan_after_compute(self) -> None:
        """compute_indicators must fill all NaN values (docstring guarantee)."""
        tickers = ["A1", "A2"]
        ohlcv   = _make_ohlcv(tickers, n_days=200)
        out     = compute_indicators(ohlcv, tickers)
        n_nan   = int(out.isna().sum().sum())
        assert n_nan == 0, f"Expected 0 NaN cells, got {n_nan}"

    def test_single_ticker(self) -> None:
        """compute_indicators must work with exactly one ticker."""
        tickers = ["SOLO"]
        ohlcv   = _make_ohlcv(tickers, n_days=150)
        out     = compute_indicators(ohlcv, tickers)
        assert out.shape == (150, N_INDICATORS)

    def test_indicator_names_present(self) -> None:
        """All INDICATOR_NAMES must appear as level-0 values in the output columns."""
        tickers = ["T1"]
        ohlcv   = _make_ohlcv(tickers)
        out     = compute_indicators(ohlcv, tickers)
        computed_indicators = out.columns.get_level_values("indicator").unique().tolist()
        for name in INDICATOR_NAMES:
            assert name in computed_indicators, f"Indicator '{name}' missing from output"


# ---------------------------------------------------------------------------
# standardize_features
# ---------------------------------------------------------------------------

class TestStandardizeFeatures:
    """Tests for standardize_features()."""

    def _make_features(self, n_rows: int, n_cols: int,
                       mean: float = 0.0, std: float = 1.0,
                       seed: int = 0) -> pd.DataFrame:
        rng   = np.random.default_rng(seed)
        dates = pd.bdate_range("2020-01-01", periods=n_rows)
        data  = rng.normal(loc=mean, scale=std, size=(n_rows, n_cols))
        return pd.DataFrame(data, index=dates,
                            columns=[f"feat_{i}" for i in range(n_cols)])

    def test_no_leakage(self) -> None:
        """Test set must be standardized with TRAIN statistics, not test statistics.

        If train ~ N(0, 1) and test ~ N(3, 1), the standardised test mean
        should be close to 3 (using train μ=0, σ=1), not 0 (using test stats).
        """
        train = self._make_features(200, 5, mean=0.0, std=1.0, seed=10)
        test  = self._make_features(50,  5, mean=3.0, std=1.0, seed=11)
        _, test_norm = standardize_features(train, test)
        # Using train stats: test_norm ≈ N(3, 1); mean should be well above 0
        assert test_norm.values.mean() > 1.5, (
            "Test features should be normalised with TRAIN mean/std; "
            "the test distribution mean (≈3) should remain high"
        )

    def test_train_norm_mean_near_zero(self) -> None:
        """Training features standardised by their own statistics have mean ≈ 0."""
        train = self._make_features(300, 6, mean=0.0, std=1.0, seed=20)
        dummy = self._make_features(50,  6, mean=0.0, std=1.0, seed=21)
        train_norm, _ = standardize_features(train, dummy)
        assert abs(train_norm.values.mean()) < 0.3, "Normalised train mean should be ≈ 0"

    def test_clipped_to_five(self) -> None:
        """All output values must be in [-5, 5]."""
        train = self._make_features(100, 4, mean=0.0, std=1.0, seed=30)
        # Extreme test outliers
        test  = self._make_features(20,  4, mean=100.0, std=1.0, seed=31)
        _, test_norm = standardize_features(train, test)
        assert float(test_norm.max().max()) <= 5.0
        assert float(test_norm.min().min()) >= -5.0

    def test_output_shapes_match_inputs(self) -> None:
        """Output DataFrames must have the same shape as the inputs."""
        train = self._make_features(200, 8)
        test  = self._make_features(60,  8)
        train_norm, test_norm = standardize_features(train, test)
        assert train_norm.shape == train.shape
        assert test_norm.shape  == test.shape

    def test_zero_variance_feature_handled(self) -> None:
        """Constant-value features (zero variance) must not produce NaN or inf."""
        dates_train = pd.bdate_range("2020-01-01", periods=100)
        dates_test  = pd.bdate_range("2020-06-01", periods=30)
        train = pd.DataFrame({"const": np.ones(100), "rand": np.random.randn(100)},
                             index=dates_train)
        test  = pd.DataFrame({"const": np.ones(30),  "rand": np.random.randn(30)},
                             index=dates_test)
        train_norm, test_norm = standardize_features(train, test)
        assert not train_norm.isna().any().any()
        assert not test_norm.isna().any().any()


# ---------------------------------------------------------------------------
# UnrealizedReturnTracker
# ---------------------------------------------------------------------------

class TestUnrealizedReturnTracker:
    """Tests for UnrealizedReturnTracker."""

    def test_initial_returns_all_zero(self) -> None:
        """Without any update, unrealised returns must all be 0."""
        tracker = UnrealizedReturnTracker(n_assets=4)
        ur = tracker.get_unrealized_returns(np.array([100.0, 50.0, 200.0, 30.0]))
        np.testing.assert_array_equal(ur, np.zeros(4))

    def test_buy_and_price_rise(self) -> None:
        """After buying at 100 and price moving to 110, ur = 0.10."""
        tracker = UnrealizedReturnTracker(n_assets=1)
        tracker.update(np.array([1.0]), np.array([100.0]))   # buy at 100
        ur = tracker.get_unrealized_returns(np.array([110.0]))  # price now 110
        assert ur[0] == pytest.approx(0.10, rel=1e-6)

    def test_buy_and_price_fall(self) -> None:
        """After buying at 100 and price falling to 80, ur = -0.20."""
        tracker = UnrealizedReturnTracker(n_assets=1)
        tracker.update(np.array([1.0]), np.array([100.0]))
        ur = tracker.get_unrealized_returns(np.array([80.0]))
        assert ur[0] == pytest.approx(-0.20, rel=1e-6)

    def test_no_position_ur_stays_zero(self) -> None:
        """Zero-weight position after an update gives ur = 0."""
        tracker = UnrealizedReturnTracker(n_assets=2)
        tracker.update(np.array([0.0, 1.0]), np.array([100.0, 50.0]))
        ur = tracker.get_unrealized_returns(np.array([200.0, 60.0]))
        # Asset 0 was never bought → ur[0] == 0
        assert ur[0] == pytest.approx(0.0)
        # Asset 1 was bought at 50, now 60 → ur[1] = 0.20
        assert ur[1] == pytest.approx(0.20, rel=1e-6)

    def test_output_shape_matches_n_assets(self) -> None:
        """get_unrealized_returns must return an array of length n_assets."""
        n = 7
        tracker = UnrealizedReturnTracker(n_assets=n)
        ur = tracker.get_unrealized_returns(np.ones(n) * 42.0)
        assert ur.shape == (n,)

    def test_cost_basis_update_on_rebalance(self) -> None:
        """Cost basis resets correctly when a position is opened fresh."""
        tracker = UnrealizedReturnTracker(n_assets=1)
        # Open at 50
        tracker.update(np.array([1.0]), np.array([50.0]))
        # Close (sell all)
        tracker.update(np.array([0.0]), np.array([60.0]))
        # Re-open at 80
        tracker.update(np.array([1.0]), np.array([80.0]))
        ur = tracker.get_unrealized_returns(np.array([100.0]))
        # Cost basis should be 80 (fresh position), ur = 100/80 - 1 = 0.25
        assert ur[0] == pytest.approx(0.25, rel=1e-6)
