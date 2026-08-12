"""Tests for behavioral overlay modules (src/behavioral.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.behavioral import LossAversionOverlay, OverconfidenceOverlay, apply_behavioral_overlay


# ---------------------------------------------------------------------------
# LossAversionOverlay
# ---------------------------------------------------------------------------

class TestLossAversionOverlay:
    """Tests for LossAversionOverlay.apply()."""

    def test_la_overlay_basic(self) -> None:
        """Assets in the loss region get more weight than neutral assets."""
        overlay = LossAversionOverlay(
            theta_loss=-0.06, theta_gain=0.04,
            kappa_loss=0.22,  kappa_gain=0.18, eta_LA=0.78,
        )
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        # ur[0] below theta_loss → loss region (higher weight)
        # ur[1] neutral
        # ur[2] above theta_gain → gain region (lower weight)
        # ur[3] neutral
        ur = np.array([-0.10, 0.0, 0.10, -0.02])
        result = overlay.apply(weights, ur)

        assert result.sum() <= 0.78 + 1e-6, "LA risky sum should be ≤ eta_LA"
        assert np.all(result >= 0), "All weights must be non-negative"
        assert result[0] > result[1], (
            "Below-loss asset should get higher weight than neutral asset"
        )

    def test_la_overlay_cash_allocation(self) -> None:
        """With all-neutral unrealised returns the risky sum equals eta_LA exactly."""
        overlay = LossAversionOverlay(eta_LA=0.80)
        weights = np.ones(5) / 5
        ur      = np.zeros(5)
        result  = overlay.apply(weights, ur)
        assert abs(result.sum() - 0.80) < 1e-6, "Risky sum should equal eta_LA"

    def test_la_gain_region_reduces_weight(self) -> None:
        """Assets with ur above theta_gain receive less weight than neutral assets."""
        overlay = LossAversionOverlay(
            theta_loss=-0.06, theta_gain=0.04, kappa_gain=0.18, eta_LA=0.78
        )
        weights = np.array([0.5, 0.5])
        ur      = np.array([0.10, 0.0])  # ur[0] in gain region
        result  = overlay.apply(weights, ur)
        assert result[0] < result[1], "Gain-region asset should get less weight"

    def test_la_edge_all_above_threshold(self) -> None:
        """When all assets are in the gain region, weights are non-negative and sum ≤ eta_LA."""
        overlay = LossAversionOverlay(
            theta_loss=-0.06, theta_gain=0.04,
            kappa_loss=0.22,  kappa_gain=0.18, eta_LA=0.78,
        )
        weights = np.ones(3) / 3
        ur      = np.array([0.10, 0.15, 0.08])  # all above theta_gain
        result  = overlay.apply(weights, ur)
        assert result.sum() <= 0.78 + 1e-6
        assert np.all(result >= 0)

    def test_la_active_mask_zeroes_inactive(self) -> None:
        """Inactive assets receive exactly zero weight."""
        overlay = LossAversionOverlay(eta_LA=0.78)
        weights = np.array([0.5, 0.5])
        ur      = np.zeros(2)
        mask    = np.array([True, False])
        result  = overlay.apply(weights, ur, active_mask=mask)
        assert result[1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# OverconfidenceOverlay
# ---------------------------------------------------------------------------

class TestOverconfidenceOverlay:
    """Tests for OverconfidenceOverlay.apply()."""

    def test_oc_overlay_leveraged(self) -> None:
        """OC portfolio gross exposure must equal eta_OC (> 1 → leveraged)."""
        overlay = OverconfidenceOverlay(
            theta_up=0.06, theta_dd=-0.07,
            lambda_up=0.26, lambda_dd=0.20, eta_OC=1.18,
        )
        weights = np.array([0.25, 0.25, 0.25, 0.25])
        ur      = np.array([0.10, -0.10, 0.0, 0.0])
        result  = overlay.apply(weights, ur)
        assert abs(result.sum() - 1.18) < 1e-5, "OC sum should equal eta_OC"
        assert np.all(result >= 0)

    def test_oc_edge_single_asset(self) -> None:
        """Single-asset OC portfolio: weight equals eta_OC."""
        overlay = OverconfidenceOverlay(eta_OC=1.15)
        weights = np.array([1.0])
        ur      = np.array([0.10])   # above theta_up → boosted
        result  = overlay.apply(weights, ur)
        assert abs(result.sum() - 1.15) < 1e-5

    def test_oc_all_neutral(self) -> None:
        """When no asset exceeds either threshold, result still sums to eta_OC."""
        overlay = OverconfidenceOverlay(eta_OC=1.10)
        weights = np.array([0.5, 0.5])
        ur      = np.array([0.0, 0.0])
        result  = overlay.apply(weights, ur)
        assert abs(result.sum() - 1.10) < 1e-5

    def test_oc_active_mask_zeroes_inactive(self) -> None:
        """Inactive assets receive zero weight; active assets still sum to eta_OC."""
        overlay = OverconfidenceOverlay(eta_OC=1.15)
        weights = np.array([0.5, 0.5])
        ur      = np.zeros(2)
        mask    = np.array([True, False])
        result  = overlay.apply(weights, ur, active_mask=mask)
        assert result[1] == pytest.approx(0.0)
        assert abs(result.sum() - 1.15) < 1e-5


# ---------------------------------------------------------------------------
# apply_behavioral_overlay
# ---------------------------------------------------------------------------

class TestApplyBehavioralOverlay:
    """Tests for the dispatch function apply_behavioral_overlay()."""

    def test_neutral_mode_returns_unchanged(self) -> None:
        """Neutral mode must return a copy of the baseline weights."""
        weights = np.array([0.3, 0.4, 0.3])
        ur      = np.array([0.05, -0.05, 0.0])
        result  = apply_behavioral_overlay("neutral", weights, ur)
        np.testing.assert_array_almost_equal(result, weights)

    def test_neutral_mode_is_copy(self) -> None:
        """Neutral mode must return a new array (not the same object)."""
        weights = np.array([0.4, 0.6])
        ur      = np.zeros(2)
        result  = apply_behavioral_overlay("neutral", weights, ur)
        assert result is not weights

    def test_loss_aversion_mode_dispatches(self) -> None:
        """LA mode returns a risky sum ≤ eta_LA."""
        weights = np.ones(4) / 4
        ur      = np.zeros(4)
        result  = apply_behavioral_overlay(
            "loss_aversion", weights, ur,
            la_params={"eta_LA": 0.78},
        )
        assert result.sum() <= 0.78 + 1e-6

    def test_overconfidence_mode_dispatches(self) -> None:
        """OC mode returns a risky sum equal to eta_OC."""
        weights = np.ones(4) / 4
        ur      = np.zeros(4)
        result  = apply_behavioral_overlay(
            "overconfidence", weights, ur,
            oc_params={"eta_OC": 1.18},
        )
        assert abs(result.sum() - 1.18) < 1e-5

    def test_invalid_mode_raises_value_error(self) -> None:
        """An unrecognised mode string must raise ValueError."""
        with pytest.raises(ValueError):
            apply_behavioral_overlay("random_mode", np.array([0.5, 0.5]), np.zeros(2))


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------

class TestParameterValidation:
    """Both overlays should reject out-of-range parameters at construction time."""

    def test_la_eta_too_large(self) -> None:
        """eta_LA > 0.95 must raise AssertionError."""
        with pytest.raises((AssertionError, ValueError)):
            LossAversionOverlay(eta_LA=1.5)

    def test_la_eta_too_small(self) -> None:
        """eta_LA < 0.60 must raise AssertionError."""
        with pytest.raises((AssertionError, ValueError)):
            LossAversionOverlay(eta_LA=0.3)

    def test_oc_eta_too_small(self) -> None:
        """eta_OC < 1.05 must raise AssertionError."""
        with pytest.raises((AssertionError, ValueError)):
            OverconfidenceOverlay(eta_OC=0.5)

    def test_oc_eta_too_large(self) -> None:
        """eta_OC > 1.40 must raise AssertionError."""
        with pytest.raises((AssertionError, ValueError)):
            OverconfidenceOverlay(eta_OC=2.0)

    def test_la_theta_loss_out_of_range(self) -> None:
        """theta_loss > 0 must raise AssertionError."""
        with pytest.raises((AssertionError, ValueError)):
            LossAversionOverlay(theta_loss=0.05)

    def test_oc_theta_dd_positive(self) -> None:
        """theta_dd > -0.01 must raise AssertionError."""
        with pytest.raises((AssertionError, ValueError)):
            OverconfidenceOverlay(theta_dd=0.01)
