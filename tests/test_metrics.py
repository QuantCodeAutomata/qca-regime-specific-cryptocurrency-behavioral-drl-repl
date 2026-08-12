"""Tests for src/metrics.py: compute_metrics, compute_cumulative_wealth."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.metrics import compute_cumulative_wealth, compute_metrics

# Shared test date index (250 trading days)
_DATES = pd.bdate_range("2021-01-01", periods=250)


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    """Tests for compute_metrics()."""

    def test_fcr_positive_returns(self) -> None:
        """A series of consistently positive returns must yield FCR > 0.

        FCR = prod(1 + r) - 1; for r=0.001 over 250 days this is ≈ 0.284.
        """
        series  = pd.Series(np.full(250, 0.001), index=_DATES)
        metrics = compute_metrics(series, ann_factor=252)
        assert metrics["FCR"] > 0.0

    def test_fcr_zero_returns(self) -> None:
        """All-zero returns must yield FCR == 0 (relative to the initial wealth)."""
        series  = pd.Series(np.zeros(250), index=_DATES)
        metrics = compute_metrics(series, ann_factor=252)
        # Cumulative product of (1+0) = 1, FCR = 1 - 1 = 0
        assert abs(metrics["FCR"]) < 1e-9

    def test_sharpe_known_direction(self) -> None:
        """Positive-mean noisy returns produce a positive Sharpe ratio."""
        rng    = np.random.default_rng(42)
        n      = len(_DATES)          # 250 — avoids index-length mismatch
        r      = rng.normal(loc=0.001, scale=0.01, size=n)
        series = pd.Series(r, index=_DATES)
        metrics = compute_metrics(series, ann_factor=252)
        # Mean > 0, std > 0 → Sharpe should be positive
        if not np.isnan(metrics["Sharpe"]):
            assert metrics["Sharpe"] > 0

    def test_mdd_monotone_increasing(self) -> None:
        """Monotonically increasing wealth produces zero maximum drawdown.

        quantstats.stats.max_drawdown returns a non-positive float.
        For a never-declining wealth curve the value must be 0.0.
        """
        series  = pd.Series(np.full(200, 0.002), index=_DATES[:200])
        metrics = compute_metrics(series, ann_factor=252)
        assert abs(metrics["MDD"]) == pytest.approx(0.0, abs=1e-6)

    def test_mdd_single_drop(self) -> None:
        """A 10 % one-day drop produces a meaningful drawdown magnitude.

        quantstats stores MDD as a *negative* fraction, so we compare
        absolute values.
        """
        returns = np.full(200, 0.001)
        returns[100] = -0.10    # sharp single-day loss
        series  = pd.Series(returns, index=_DATES[:200])
        metrics = compute_metrics(series, ann_factor=252)
        # |MDD| should be at least 5 % (generous tolerance for recovery)
        assert abs(metrics["MDD"]) > 0.05

    def test_annualized_return_range(self) -> None:
        """AR for small daily returns (−1 % to +1 %) is within [−0.99, +5]."""
        rng    = np.random.default_rng(0)
        n      = len(_DATES)          # 250 — avoids index-length mismatch
        series = pd.Series(rng.uniform(-0.01, 0.01, n), index=_DATES)
        metrics = compute_metrics(series, ann_factor=252)
        assert -0.99 < metrics["AR"] < 5.0

    def test_metrics_returns_required_keys(self) -> None:
        """compute_metrics must include FCR, AR, Sharpe, Vol, MDD keys."""
        series  = pd.Series(np.zeros(100), index=_DATES[:100])
        metrics = compute_metrics(series, ann_factor=252)
        for key in ("FCR", "AR", "Sharpe", "Vol", "MDD"):
            assert key in metrics, f"Key '{key}' missing from metrics dict"

    def test_vol_positive_for_random_returns(self) -> None:
        """Volatility must be strictly positive for a random return series."""
        rng     = np.random.default_rng(7)
        series  = pd.Series(rng.standard_normal(200) * 0.01, index=_DATES[:200])
        metrics = compute_metrics(series, ann_factor=252)
        assert metrics["Vol"] > 0

    def test_single_period_returns_no_error(self) -> None:
        """compute_metrics must not raise for a 1-element series."""
        series  = pd.Series([0.005], index=_DATES[:1])
        metrics = compute_metrics(series, ann_factor=252)
        assert isinstance(metrics, dict)


# ---------------------------------------------------------------------------
# compute_cumulative_wealth
# ---------------------------------------------------------------------------

class TestComputeCumulativeWealth:
    """Tests for compute_cumulative_wealth()."""

    def test_starts_at_one(self) -> None:
        """First wealth value equals initial * (1 + first_return)."""
        returns = np.zeros(100)
        series  = pd.Series(returns, index=_DATES[:100])
        cw      = compute_cumulative_wealth(series)
        # With zero returns cumprod stays at 1.0 * (1+0) = 1.0
        assert cw.iloc[0] == pytest.approx(1.0)

    def test_same_length_as_input(self) -> None:
        """Output must have the same length as the input series."""
        series = pd.Series(np.zeros(150), index=_DATES[:150])
        cw     = compute_cumulative_wealth(series)
        assert len(cw) == len(series)

    def test_monotone_for_positive_returns(self) -> None:
        """Strictly positive returns produce a strictly increasing wealth curve."""
        series = pd.Series(np.full(100, 0.001), index=_DATES[:100])
        cw     = compute_cumulative_wealth(series)
        diffs  = np.diff(cw.values)
        assert np.all(diffs > 0), "Wealth should be strictly increasing"

    def test_ends_below_one_for_constant_loss(self) -> None:
        """Constant negative return must end below 1.0."""
        series = pd.Series(np.full(50, -0.002), index=_DATES[:50])
        cw     = compute_cumulative_wealth(series)
        assert cw.iloc[-1] < 1.0

    def test_preserves_index(self) -> None:
        """Cumulative wealth series must share the same index as the input."""
        idx    = _DATES[:80]
        series = pd.Series(np.zeros(80), index=idx)
        cw     = compute_cumulative_wealth(series)
        pd.testing.assert_index_equal(cw.index, idx)

    def test_custom_initial_wealth(self) -> None:
        """initial parameter should shift the starting level."""
        series = pd.Series(np.zeros(50), index=_DATES[:50])
        cw     = compute_cumulative_wealth(series, initial=100.0)
        assert cw.iloc[0] == pytest.approx(100.0)

    def test_zero_return_stays_flat(self) -> None:
        """All-zero daily returns keep wealth constant at 1.0 throughout."""
        series = pd.Series(np.zeros(100), index=_DATES[:100])
        cw     = compute_cumulative_wealth(series)
        np.testing.assert_allclose(cw.values, 1.0, atol=1e-10)
