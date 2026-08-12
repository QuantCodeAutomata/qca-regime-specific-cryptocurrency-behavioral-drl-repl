"""
Behavioral position-sizing overlays for regime-specific cryptocurrency DRL.

Implements Loss Aversion and Overconfidence multiplier overlays applied to
a neutral RL baseline allocation.  The formulas follow the paper's methodology
(custom implementation; no equivalent library found via Context7).

Paper equations:
  Loss Aversion:     m_i^LA = 1 + kappa_loss  if ur_i <= theta_loss
                              1 - kappa_gain   if ur_i >= theta_gain
                              1                otherwise
  Overconfidence:    m_i^OC = 1 + lambda_up   if ur_i >= theta_up
                              1 + lambda_dd    if ur_i <= theta_dd
                              1                otherwise
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loss Aversion Overlay
# ---------------------------------------------------------------------------

class LossAversionOverlay:
    """
    Loss-aversion behavioral position-sizing overlay.

    Increases allocation to assets sitting at an unrealised loss
    (``ur_i <= theta_loss``) and trims allocation to assets sitting at an
    unrealised gain (``ur_i >= theta_gain``).  The resulting portfolio is
    scaled so the total risky exposure equals ``eta_LA``; the remainder
    (``1 - eta_LA``) is held in cash earning zero return.

    Parameters
    ----------
    theta_loss : float
        Unrealised-return threshold below which loss-aversion kicks in.
        Grid-search range: [-0.10, 0.0].
    theta_gain : float
        Unrealised-return threshold above which gain-aversion kicks in.
        Grid-search range: [0.0, 0.10].
    kappa_loss : float
        Multiplicative boost applied in the loss region.
        Grid-search range: [0.05, 0.40].
    kappa_gain : float
        Multiplicative trim applied in the gain region.
        Grid-search range: [0.05, 0.40].
    eta_LA : float
        Total risky exposure; cash = 1 - eta_LA.
        Grid-search range: [0.60, 0.95].
    """

    def __init__(
        self,
        theta_loss: float = -0.06,
        theta_gain: float = 0.04,
        kappa_loss: float = 0.22,
        kappa_gain: float = 0.18,
        eta_LA: float = 0.78,
    ) -> None:
        assert -0.10 <= theta_loss <= 0.0, "theta_loss must be in [-0.10, 0.0]"
        assert 0.0 <= theta_gain <= 0.10, "theta_gain must be in [0.0, 0.10]"
        assert 0.05 <= kappa_loss <= 0.40, "kappa_loss must be in [0.05, 0.40]"
        assert 0.05 <= kappa_gain <= 0.40, "kappa_gain must be in [0.05, 0.40]"
        assert 0.60 <= eta_LA <= 0.95, "eta_LA must be in [0.60, 0.95]"

        self.theta_loss = theta_loss
        self.theta_gain = theta_gain
        self.kappa_loss = kappa_loss
        self.kappa_gain = kappa_gain
        self.eta_LA = eta_LA

    # ------------------------------------------------------------------
    def apply(
        self,
        baseline_weights: np.ndarray,
        unrealized_returns: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Apply the loss-aversion multiplier overlay to baseline portfolio weights.

        Parameters
        ----------
        baseline_weights : np.ndarray, shape (N,)
            Neutral RL policy weights, summing to 1.
        unrealized_returns : np.ndarray, shape (N,)
            Per-asset unrealised return ``ur_i`` at the current step.
        active_mask : np.ndarray of bool, shape (N,), optional
            If provided, only assets where ``active_mask[i] == True`` receive
            non-zero allocation.

        Returns
        -------
        np.ndarray, shape (N,)
            Adjusted risky weights summing to ``eta_LA``.
            Cash weight = ``1 - sum(final)``.
        """
        baseline_weights = np.asarray(baseline_weights, dtype=float)
        unrealized_returns = np.asarray(unrealized_returns, dtype=float)

        # Step 1 – per-asset multipliers
        multipliers = np.ones(len(baseline_weights))
        multipliers[unrealized_returns <= self.theta_loss] = 1.0 + self.kappa_loss
        multipliers[unrealized_returns >= self.theta_gain] = 1.0 - self.kappa_gain

        # Step 2 – element-wise product
        intermediate = baseline_weights * multipliers

        # Step 3 – zero out inactive assets
        if active_mask is not None:
            active_mask = np.asarray(active_mask, dtype=bool)
            intermediate[~active_mask] = 0.0

        # Step 4 – cross-sectional normalisation
        total = intermediate.sum()
        if total <= 0.0:
            logger.warning(
                "LossAversionOverlay: intermediate weights sum to %.6f; "
                "falling back to equal weights.",
                total,
            )
            n_active = int(active_mask.sum()) if active_mask is not None else len(intermediate)
            intermediate = np.ones(len(baseline_weights)) / max(n_active, 1)
            if active_mask is not None:
                intermediate[~active_mask] = 0.0
            total = intermediate.sum()

        intermediate = intermediate / total

        # Step 5 – scale to target risky exposure
        final = intermediate * self.eta_LA
        return final


# ---------------------------------------------------------------------------
# Overconfidence Overlay
# ---------------------------------------------------------------------------

class OverconfidenceOverlay:
    """
    Overconfidence behavioral position-sizing overlay.

    Overweights assets with large positive or negative unrealised returns,
    reflecting the tendency to over-extrapolate recent price moves.  The
    resulting portfolio is scaled to ``eta_OC > 1``, implying a leveraged
    position; zero financing cost is assumed (documented assumption).

    Parameters
    ----------
    theta_up : float
        Unrealised-return threshold above which upside overconfidence kicks in.
        Grid-search range: [0.01, 0.12].
    theta_dd : float
        Unrealised-return threshold below which drawdown overconfidence kicks in.
        Grid-search range: [-0.12, -0.01].
    lambda_up : float
        Multiplicative boost for the upside region.
        Grid-search range: [0.05, 0.40].
    lambda_dd : float
        Multiplicative boost for the drawdown region.
        Grid-search range: [0.05, 0.40].
    eta_OC : float
        Total gross exposure (> 1 implies leverage).
        Grid-search range: [1.05, 1.40].

    Notes
    -----
    Leverage financing cost is assumed to be zero throughout the paper's
    simulation, which constitutes an optimistic assumption.
    """

    def __init__(
        self,
        theta_up: float = 0.06,
        theta_dd: float = -0.07,
        lambda_up: float = 0.26,
        lambda_dd: float = 0.20,
        eta_OC: float = 1.18,
    ) -> None:
        assert 0.01 <= theta_up <= 0.12, "theta_up must be in [0.01, 0.12]"
        assert -0.12 <= theta_dd <= -0.01, "theta_dd must be in [-0.12, -0.01]"
        assert 0.05 <= lambda_up <= 0.40, "lambda_up must be in [0.05, 0.40]"
        assert 0.05 <= lambda_dd <= 0.40, "lambda_dd must be in [0.05, 0.40]"
        assert 1.05 <= eta_OC <= 1.40, "eta_OC must be in [1.05, 1.40]"

        self.theta_up = theta_up
        self.theta_dd = theta_dd
        self.lambda_up = lambda_up
        self.lambda_dd = lambda_dd
        self.eta_OC = eta_OC

    # ------------------------------------------------------------------
    def apply(
        self,
        baseline_weights: np.ndarray,
        unrealized_returns: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Apply the overconfidence multiplier overlay to baseline portfolio weights.

        Parameters
        ----------
        baseline_weights : np.ndarray, shape (N,)
            Neutral RL policy weights, summing to 1.
        unrealized_returns : np.ndarray, shape (N,)
            Per-asset unrealised return ``ur_i`` at the current step.
        active_mask : np.ndarray of bool, shape (N,), optional
            If provided, only assets where ``active_mask[i] == True`` receive
            non-zero allocation.

        Returns
        -------
        np.ndarray, shape (N,)
            Adjusted weights with gross exposure summing to ``eta_OC``
            (leveraged portfolio; sum > 1).
        """
        baseline_weights = np.asarray(baseline_weights, dtype=float)
        unrealized_returns = np.asarray(unrealized_returns, dtype=float)

        # Step 1 – per-asset multipliers
        multipliers = np.ones(len(baseline_weights))
        multipliers[unrealized_returns >= self.theta_up] = 1.0 + self.lambda_up
        multipliers[unrealized_returns <= self.theta_dd] = 1.0 + self.lambda_dd

        # Step 2 – element-wise product
        intermediate = baseline_weights * multipliers

        # Step 3 – zero out inactive assets
        if active_mask is not None:
            active_mask = np.asarray(active_mask, dtype=bool)
            intermediate[~active_mask] = 0.0

        # Step 4 – cross-sectional normalisation
        total = intermediate.sum()
        if total <= 0.0:
            logger.warning(
                "OverconfidenceOverlay: intermediate weights sum to %.6f; "
                "falling back to equal weights.",
                total,
            )
            n_active = int(active_mask.sum()) if active_mask is not None else len(intermediate)
            intermediate = np.ones(len(baseline_weights)) / max(n_active, 1)
            if active_mask is not None:
                intermediate[~active_mask] = 0.0
            total = intermediate.sum()

        intermediate = intermediate / total

        # Step 5 – scale to target gross exposure (leverage allowed)
        final = intermediate * self.eta_OC
        return final


# ---------------------------------------------------------------------------
# Dispatch helper
# ---------------------------------------------------------------------------

def apply_behavioral_overlay(
    mode: str,
    baseline_weights: np.ndarray,
    unrealized_returns: np.ndarray,
    la_params: Optional[Dict] = None,
    oc_params: Optional[Dict] = None,
    active_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Dispatch to the appropriate behavioral overlay given ``mode``.

    Parameters
    ----------
    mode : str
        One of ``'neutral'``, ``'loss_aversion'``, or ``'overconfidence'``.
    baseline_weights : np.ndarray, shape (N,)
        Neutral RL policy weights.
    unrealized_returns : np.ndarray, shape (N,)
        Per-asset unrealised returns.
    la_params : dict, optional
        Keyword arguments forwarded to :class:`LossAversionOverlay`.
        Defaults to class defaults when ``None``.
    oc_params : dict, optional
        Keyword arguments forwarded to :class:`OverconfidenceOverlay`.
        Defaults to class defaults when ``None``.
    active_mask : np.ndarray of bool, shape (N,), optional
        Mask of tradeable assets passed to the chosen overlay.

    Returns
    -------
    np.ndarray
        Adjusted portfolio weights.

    Raises
    ------
    ValueError
        If ``mode`` is not one of the three recognised values.
    """
    valid_modes = {"neutral", "loss_aversion", "overconfidence"}
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {valid_modes!r}; got {mode!r}")

    if mode == "neutral":
        return np.asarray(baseline_weights, dtype=float).copy()

    if mode == "loss_aversion":
        overlay = LossAversionOverlay(**(la_params or {}))
        return overlay.apply(baseline_weights, unrealized_returns, active_mask)

    # mode == "overconfidence"
    overlay = OverconfidenceOverlay(**(oc_params or {}))
    return overlay.apply(baseline_weights, unrealized_returns, active_mask)
