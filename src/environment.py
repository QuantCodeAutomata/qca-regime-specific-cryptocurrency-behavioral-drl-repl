"""Portfolio environment for RL training - gymnasium-compatible.

Custom implementation: no library equivalent exists for a behavioral
portfolio environment with per-asset active masks and unrealized-return
tracking as described in the paper.
"""

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class PortfolioEnv(gym.Env):
    """Daily-rebalancing long-only portfolio environment.

    At each timestep the agent submits raw logits (one per asset).  The
    environment converts them to portfolio weights via masked softmax, computes
    the net portfolio return after transaction costs, and advances the clock by
    one trading day.

    Observation
    -----------
    Concatenation of:
      * flattened normalised indicator features for all assets at time *t*
        (shape ``N * K``, where *K* is the number of indicators per asset)
      * per-asset cumulative unrealised returns since episode start (shape ``N``)

    Total observation dimension: ``N * K + N``.

    Action
    ------
    Raw logits of shape ``(N,)``.  Long-only weights are obtained by applying
    a (possibly masked) softmax.

    Reward
    ------
    Net portfolio return = gross return − ``transaction_cost × turnover``.
    """

    metadata: Dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        returns: pd.DataFrame,
        features: pd.DataFrame,
        n_assets: int,
        transaction_cost: float = 0.001,
        initial_wealth: float = 1.0,
        active_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Initialise the portfolio environment.

        Parameters
        ----------
        returns:
            Daily simple returns, shape ``(T, N)``.  Each column is one asset.
        features:
            Normalised features with a MultiIndex ``(indicator, ticker)`` on the
            columns, shape ``(T, N * K)``.
        n_assets:
            Number of tradeable assets *N*.
        transaction_cost:
            Proportional round-trip transaction cost (default 0.001 = 10 bps).
        initial_wealth:
            Starting portfolio value (default 1.0).
        active_mask:
            Boolean array of shape ``(T, N)``.  ``True`` means the asset is
            tradeable at that timestep.  ``None`` means all assets are always
            active.
        """
        super().__init__()

        self._returns_array: np.ndarray = returns.values.astype(np.float32)
        self._features_array: np.ndarray = features.values.astype(np.float32)

        self._N: int = n_assets
        self._T: int = len(returns)
        self.transaction_cost: float = transaction_cost
        self.initial_wealth: float = initial_wealth
        self.active_mask: Optional[np.ndarray] = active_mask

        n_indicators: int = self._features_array.shape[1] // n_assets
        self._n_indicators: int = n_indicators
        obs_dim: int = n_assets * n_indicators + n_assets

        self.observation_space: spaces.Box = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space: spaces.Box = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_assets,),
            dtype=np.float32,
        )

        # Mutable episode state — initialised properly in reset().
        self._t: int = 0
        self._weights: np.ndarray = np.ones(n_assets, dtype=np.float32) / n_assets
        self._wealth: float = initial_wealth
        self._ur: np.ndarray = np.zeros(n_assets, dtype=np.float32)

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def T(self) -> int:
        """Total number of trading days in the episode."""
        return self._T

    @property
    def N(self) -> int:
        """Number of assets in the universe."""
        return self._N

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to the beginning of the time series.

        Parameters
        ----------
        seed:
            Random seed (passed to the parent; environment is otherwise
            deterministic).
        options:
            Unused.

        Returns
        -------
        observation:
            Initial observation at ``t = 0``.
        info:
            Empty dict.
        """
        super().reset(seed=seed)
        self._t = 0
        self._weights = np.ones(self._N, dtype=np.float32) / self._N
        self._wealth = self.initial_wealth
        self._ur = np.zeros(self._N, dtype=np.float32)
        return self._get_observation(), {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one trading day.

        Parameters
        ----------
        action:
            Raw logits of shape ``(N,)`` before masked softmax.

        Returns
        -------
        observation:
            Next observation at ``t + 1``.
        reward:
            Net portfolio return for this step.
        terminated:
            ``True`` when the episode reaches the last timestep.
        truncated:
            Always ``False`` (no time-limit truncation separate from the data).
        info:
            Dict containing ``weights``, ``gross_return``, ``turnover``,
            and ``wealth``.
        """
        new_weights: np.ndarray = self._apply_softmax_mask(action)

        turnover: float = float(np.sum(np.abs(new_weights - self._weights)) / 2.0)
        period_returns: np.ndarray = self._returns_array[self._t]

        portfolio_gross_return: float = float(np.dot(new_weights, period_returns))
        net_return: float = portfolio_gross_return - self.transaction_cost * turnover

        self._wealth *= 1.0 + net_return
        # Update cumulative unrealised returns per asset (compound from episode start).
        self._ur = (1.0 + self._ur) * (1.0 + period_returns) - 1.0
        self._weights = new_weights.copy()
        self._t += 1

        terminated: bool = self._t >= self._T - 1
        obs: np.ndarray = self._get_observation()
        info: Dict[str, Any] = {
            "weights": new_weights,
            "gross_return": portfolio_gross_return,
            "turnover": turnover,
            "wealth": self._wealth,
        }
        return obs, net_return, terminated, False, info

    def render(self) -> None:
        """Rendering is not implemented for this environment."""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        """Build the observation vector at the current timestep.

        Returns
        -------
        np.ndarray
            Shape ``(N * K + N,)``.  NaN values are replaced with 0.
        """
        t: int = min(self._t, self._T - 1)
        feat: np.ndarray = np.nan_to_num(self._features_array[t], nan=0.0)
        ur: np.ndarray = np.nan_to_num(self._ur, nan=0.0)
        return np.concatenate([feat, ur]).astype(np.float32)

    def _apply_softmax_mask(self, logits: np.ndarray) -> np.ndarray:
        """Convert raw logits to long-only portfolio weights.

        Inactive assets (per ``active_mask``) are forced to ``-1e9`` before
        the softmax so that they receive near-zero weight.

        Parameters
        ----------
        logits:
            Raw pre-softmax logits, shape ``(N,)``.

        Returns
        -------
        np.ndarray
            Portfolio weights summing to 1, shape ``(N,)``.
        """
        logits = np.array(logits, dtype=np.float64)
        if self.active_mask is not None:
            t: int = min(self._t, self._T - 1)
            mask: np.ndarray = self.active_mask[t]  # (N,) boolean
            logits[~mask] = -1e9

        # Numerically stable softmax.
        shifted: np.ndarray = logits - np.max(logits)
        exp_l: np.ndarray = np.exp(shifted)
        weights: np.ndarray = exp_l / (exp_l.sum() + 1e-10)
        return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def compute_episode_return(env: PortfolioEnv, policy_fn: Callable) -> float:
    """Run one full episode deterministically and return the compound return.

    Parameters
    ----------
    env:
        An initialised :class:`PortfolioEnv` instance.
    policy_fn:
        Callable ``f(obs: np.ndarray) -> np.ndarray`` that maps an observation
        to raw action logits of shape ``(N,)``.

    Returns
    -------
    float
        Total compound return minus 1 (e.g. ``0.15`` means +15 %).
    """
    obs, _ = env.reset()
    compound: float = 1.0
    done: bool = False
    while not done:
        action: np.ndarray = policy_fn(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        compound *= 1.0 + reward
        done = terminated or truncated
    return float(compound - 1.0)
