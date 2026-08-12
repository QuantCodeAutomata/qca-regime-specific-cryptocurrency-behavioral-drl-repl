"""
TimesNet one-step-ahead market return forecaster.

Custom PyTorch implementation of TimesNet for univariate time-series
forecasting.  Reference: "TimesNet: Temporal 2D-Variation Modeling for
General Time Series Analysis" (Wu et al., ICLR 2023).

Key idea: transform the 1-D time series into 2-D representations using
FFT-based period detection, then apply 2-D convolutions to capture
both intra- and inter-period variations.

Also includes a lightweight :class:`LinearForecaster` (OLS) as a fast
drop-in alternative for debugging and testing.
"""

from __future__ import annotations

import math
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inception_Block_V1
# ---------------------------------------------------------------------------

class Inception_Block_V1(nn.Module):
    """
    Multi-scale 2-D convolution block.

    Applies ``num_kernels`` 2-D convolutions in parallel, each with a
    different receptive field, then averages the results.  Kernel sizes are
    ``[1×1, 3×3, 5×5, ...]``.  Spatial dimensions are preserved via
    symmetric padding.

    Parameters
    ----------
    in_channels : int
        Number of input feature maps.
    out_channels : int
        Number of output feature maps per parallel convolution.
    num_kernels : int
        Number of parallel kernels (default 6).
    """

    def __init__(self, in_channels: int, out_channels: int, num_kernels: int = 6) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=2 * k + 1,
                    padding=k,
                    padding_mode="zeros",
                )
                for k in range(num_kernels)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (B, C_in, H, W)

        Returns
        -------
        torch.Tensor, shape (B, C_out, H, W)
        """
        outputs = torch.stack([conv(x) for conv in self.convs], dim=0)  # (K, B, C_out, H, W)
        return outputs.mean(dim=0)


# ---------------------------------------------------------------------------
# TimesBlock
# ---------------------------------------------------------------------------

class TimesBlock(nn.Module):
    """
    Core TimesNet block: FFT-based period detection followed by 2-D convolution.

    For each of the ``top_k`` dominant periods discovered via FFT, the block:
      1. Reshapes the 1-D token sequence into a 2-D (cycles × period) grid.
      2. Applies a two-layer 2-D convolutional FFN (inception-style).
      3. Flattens back to 1-D and truncates to the original length.
    The contributions from all ``top_k`` periods are aggregated using
    amplitude-weighted softmax.

    Parameters
    ----------
    seq_len : int
        Input sequence length.
    d_model : int
        Token embedding dimension (default 64).
    d_ff : int
        Inner dimension of the 2-D FFN (default 64).
    top_k : int
        Number of dominant periods to use (default 5).
    num_kernels : int
        Parallel kernels in each :class:`Inception_Block_V1` (default 6).
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int = 64,
        d_ff: int = 64,
        top_k: int = 5,
        num_kernels: int = 6,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.top_k = top_k

        # Shared 2-D FFN applied for every detected period
        self.conv = nn.Sequential(
            Inception_Block_V1(d_model, d_ff, num_kernels=num_kernels),
            nn.GELU(),
            Inception_Block_V1(d_ff, d_model, num_kernels=num_kernels),
        )

    # ------------------------------------------------------------------
    def _reshape_to_2d(
        self, x: torch.Tensor, period: int
    ) -> tuple[torch.Tensor, int, int]:
        """Pad and reshape (B, T, C) → (B, C, n_cycles, period)."""
        B, T, C = x.shape
        n_cycles = math.ceil(T / period)
        padded_len = n_cycles * period
        if padded_len > T:
            x = F.pad(x, (0, 0, 0, padded_len - T))  # pad time axis
        # (B, padded_len, C) → (B, C, n_cycles, period)
        x = x.permute(0, 2, 1).reshape(B, C, n_cycles, period)
        return x, n_cycles, padded_len

    def _reshape_to_1d(
        self, x: torch.Tensor, B: int, T: int, padded_len: int
    ) -> torch.Tensor:
        """Reshape (B, C, n_cycles, period) → (B, T, C) and truncate."""
        C = x.shape[1]
        x = x.reshape(B, C, padded_len).permute(0, 2, 1)  # (B, padded_len, C)
        return x[:, :T, :]

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (B, T, d_model)

        Returns
        -------
        torch.Tensor, shape (B, T, d_model)
        """
        B, T, C = x.shape

        # --- FFT period detection ---
        xf = torch.fft.rfft(x, dim=1)           # (B, T//2+1, C)
        amplitude = xf.abs().mean(dim=-1)        # (B, T//2+1)
        # Exclude DC component (index 0)
        amplitude_no_dc = amplitude[:, 1:]       # (B, T//2)
        mean_amp = amplitude_no_dc.mean(dim=0)   # (T//2,) – batch-averaged

        top_k = min(self.top_k, mean_amp.numel())
        top_amp, top_idx = torch.topk(mean_amp, k=top_k, largest=True)
        # Convert 0-indexed no-DC indices back to 1-indexed frequency indices
        top_freq_idx = top_idx + 1               # (top_k,)
        periods = (T // top_freq_idx.clamp(min=1)).clamp(min=1)  # (top_k,)

        # --- 2-D convolution for each dominant period ---
        contributions: List[torch.Tensor] = []
        for i in range(top_k):
            p = int(periods[i].item())
            x_2d, n_cycles, pad_len = self._reshape_to_2d(x, p)
            x_2d = self.conv(x_2d)                       # (B, C, n_cycles, p)
            x_1d = self._reshape_to_1d(x_2d, B, T, pad_len)  # (B, T, C)
            contributions.append(x_1d)

        # --- Amplitude-weighted aggregation ---
        amp_weights = F.softmax(top_amp, dim=0)          # (top_k,)
        out = sum(amp_weights[i] * contributions[i] for i in range(top_k))
        return out  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# TimesNet
# ---------------------------------------------------------------------------

class TimesNet(nn.Module):
    """
    Full TimesNet model for univariate one-step-ahead forecasting.

    Architecture
    ------------
    1. Linear embedding: 1 → d_model
    2. ``n_layers`` stacked :class:`TimesBlock` blocks with residual
       connections and layer normalisation.
    3. Linear output head: d_model → 1, applied to the last time step.

    Parameters
    ----------
    seq_len : int
        Length of the input look-back window (default 30).
    d_model : int
        Token embedding dimension (default 32).
    d_ff : int
        Inner dimension of each TimesBlock (default 32).
    n_layers : int
        Number of stacked TimesBlocks (default 2).
    top_k : int
        Dominant periods per block (default 3).
    num_kernels : int
        Parallel kernels in each Inception block (default 4).
    dropout : float
        Dropout probability applied after each block (default 0.1).
    """

    def __init__(
        self,
        seq_len: int = 30,
        d_model: int = 32,
        d_ff: int = 32,
        n_layers: int = 2,
        top_k: int = 3,
        num_kernels: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len

        self.embed = nn.Linear(1, d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TimesBlock(
                    seq_len=seq_len,
                    d_model=d_model,
                    d_ff=d_ff,
                    top_k=top_k,
                    num_kernels=num_kernels,
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (B, seq_len, 1)
            Univariate input series.

        Returns
        -------
        torch.Tensor, shape (B, 1)
            One-step-ahead forecast.
        """
        h = self.embed(x)            # (B, T, d_model)
        h = self.dropout(h)

        for block, norm in zip(self.blocks, self.norms):
            h = norm(h + block(h))   # residual + layer-norm

        # Use the last position's representation for prediction
        return self.head(h[:, -1, :])  # (B, 1)


# ---------------------------------------------------------------------------
# MarketForecaster
# ---------------------------------------------------------------------------

class MarketForecaster:
    """
    Wraps :class:`TimesNet` for training and rolling inference on a market
    return series.

    Parameters
    ----------
    seq_len : int
        Look-back window length (default 30).
    d_model : int
        TimesNet embedding dimension (default 32).
    lr : float
        Adam learning rate (default 1e-3).
    n_epochs : int
        Training epochs (default 50).
    batch_size : int
        Mini-batch size (default 32).
    device : str
        Torch device string, e.g. ``'cpu'`` or ``'cuda'`` (default ``'cpu'``).
    """

    def __init__(
        self,
        seq_len: int = 30,
        d_model: int = 32,
        lr: float = 1e-3,
        n_epochs: int = 50,
        batch_size: int = 32,
        device: str = "cpu",
    ) -> None:
        self.seq_len = seq_len
        self.d_model = d_model
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)

        self.model: Optional[TimesNet] = None

    # ------------------------------------------------------------------
    def _build_sequences(self, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert a 1-D array into (X, y) supervised learning pairs."""
        X, y = [], []
        for t in range(self.seq_len, len(series)):
            X.append(series[t - self.seq_len : t])
            y.append(series[t])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def _make_model(self) -> TimesNet:
        return TimesNet(seq_len=self.seq_len, d_model=self.d_model).to(self.device)

    # ------------------------------------------------------------------
    def fit(self, market_returns: pd.Series) -> List[float]:
        """
        Train a fresh :class:`TimesNet` on the provided return series.

        Parameters
        ----------
        market_returns : pd.Series
            Daily return series (chronological order).

        Returns
        -------
        list of float
            Per-epoch average training MSE loss.
        """
        values = market_returns.values.astype(np.float32)
        X, y = self._build_sequences(values)

        split = max(int(0.8 * len(X)), 1)
        X_train, y_train = X[:split], y[:split]

        X_t = torch.from_numpy(X_train).unsqueeze(-1).to(self.device)  # (N, T, 1)
        y_t = torch.from_numpy(y_train).unsqueeze(-1).to(self.device)  # (N, 1)

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = self._make_model()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        training_losses: List[float] = []
        self.model.train()
        for epoch in range(self.n_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(xb)
            avg_loss = epoch_loss / max(len(X_train), 1)
            training_losses.append(avg_loss)

        logger.info("MarketForecaster: training complete, final loss=%.6f", training_losses[-1])
        return training_losses

    # ------------------------------------------------------------------
    def predict_next(self, market_returns: pd.Series) -> float:
        """
        Predict the next-day return using the last ``seq_len`` observations.

        Parameters
        ----------
        market_returns : pd.Series
            Return series; must contain at least ``seq_len`` values.

        Returns
        -------
        float
            Scalar one-step-ahead forecast.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before predict_next().")

        values = market_returns.values[-self.seq_len :].astype(np.float32)
        x = torch.from_numpy(values).unsqueeze(0).unsqueeze(-1).to(self.device)  # (1, T, 1)
        self.model.eval()
        with torch.no_grad():
            out = self.model(x)
        return float(out.squeeze().item())

    # ------------------------------------------------------------------
    def predict_rolling(self, market_returns: pd.Series, start_idx: int) -> pd.Series:
        """
        Generate rolling one-step-ahead forecasts from ``start_idx`` onwards.

        The model is re-fitted every 21 calendar days (monthly) on all data
        available up to the current position for efficiency.

        Parameters
        ----------
        market_returns : pd.Series
            Full return series.
        start_idx : int
            Index (integer position) from which forecasts begin.

        Returns
        -------
        pd.Series
            Forecasts aligned to ``market_returns.index[start_idx + 1:]``.
        """
        values = market_returns.values.astype(np.float32)
        index = market_returns.index
        preds: List[float] = []

        refit_interval = 21
        next_refit = start_idx  # refit immediately at the start

        for t in range(start_idx, len(values) - 1):
            if t >= next_refit:
                subset = market_returns.iloc[: t + 1]
                if len(subset) > self.seq_len:
                    self.fit(subset)
                next_refit = t + refit_interval

            if self.model is None or len(values[:t+1]) <= self.seq_len:
                # Not enough data yet – predict zero
                preds.append(0.0)
            else:
                window = pd.Series(values[max(0, t + 1 - self.seq_len) : t + 1])
                preds.append(self.predict_next(window))

        return pd.Series(preds, index=index[start_idx + 1 :])

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Persist model weights to ``path``."""
        if self.model is None:
            raise RuntimeError("No model to save; call fit() first.")
        torch.save(self.model.state_dict(), path)
        logger.info("MarketForecaster: model saved to %s", path)

    def load(self, path: str) -> None:
        """Load model weights from ``path``."""
        self.model = self._make_model()
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        logger.info("MarketForecaster: model loaded from %s", path)


# ---------------------------------------------------------------------------
# LinearForecaster  (fast OLS fallback)
# ---------------------------------------------------------------------------

class LinearForecaster:
    """
    OLS linear regression forecaster – fast drop-in alternative to
    :class:`MarketForecaster` for testing.

    Fits a ridge-regularised OLS on the last ``seq_len`` returns to predict
    the next return.

    Parameters
    ----------
    seq_len : int
        Look-back window length (default 30).
    """

    def __init__(self, seq_len: int = 30) -> None:
        self.seq_len = seq_len
        self._coef: Optional[np.ndarray] = None
        self._intercept: float = 0.0

    def _build_sequences(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for t in range(self.seq_len, len(values)):
            X.append(values[t - self.seq_len : t])
            y.append(values[t])
        return np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)

    def fit(self, market_returns: pd.Series) -> None:
        """
        Fit OLS on the full provided return series.

        Parameters
        ----------
        market_returns : pd.Series
            Daily return series.
        """
        values = market_returns.values.astype(np.float64)
        X, y = self._build_sequences(values)
        if len(X) == 0:
            self._coef = np.zeros(self.seq_len)
            self._intercept = 0.0
            return
        # Add bias column
        X_bias = np.column_stack([X, np.ones(len(X))])
        # Normal equations with small ridge regularisation for stability
        lam = 1e-4
        A = X_bias.T @ X_bias + lam * np.eye(X_bias.shape[1])
        b = X_bias.T @ y
        params = np.linalg.solve(A, b)
        self._coef = params[: self.seq_len]
        self._intercept = float(params[-1])

    def predict_next(self, market_returns: pd.Series) -> float:
        """Predict the next return from the last ``seq_len`` values."""
        if self._coef is None:
            raise RuntimeError("Call fit() before predict_next().")
        values = market_returns.values[-self.seq_len :].astype(np.float64)
        return float(values @ self._coef + self._intercept)

    def predict_rolling(self, market_returns: pd.Series, start_idx: int) -> pd.Series:
        """
        Generate rolling OLS one-step-ahead forecasts from ``start_idx``.

        Refits every 21 days on all available data.

        Parameters
        ----------
        market_returns : pd.Series
            Full return series.
        start_idx : int
            Integer position from which forecasts begin.

        Returns
        -------
        pd.Series
            Forecasts aligned to ``market_returns.index[start_idx + 1:]``.
        """
        values = market_returns.values.astype(np.float64)
        index = market_returns.index
        preds: List[float] = []

        refit_interval = 21
        next_refit = start_idx

        for t in range(start_idx, len(values) - 1):
            if t >= next_refit:
                subset = market_returns.iloc[: t + 1]
                if len(subset) > self.seq_len:
                    self.fit(subset)
                next_refit = t + refit_interval

            if self._coef is None or len(values[:t+1]) <= self.seq_len:
                preds.append(0.0)
            else:
                window = pd.Series(values[max(0, t + 1 - self.seq_len) : t + 1])
                preds.append(self.predict_next(window))

        return pd.Series(preds, index=index[start_idx + 1 :])
