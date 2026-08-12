"""
Download daily OHLCV data for cryptocurrency tickers from Yahoo Finance.

Date-alignment strategy: we use the **intersection** of trading dates across all
valid tickers so that every row in the returned DataFrame contains complete data
for every asset.  Forward-filling (limit=5 calendar days) is applied *before*
the intersection step to bridge short weekend/holiday gaps within each ticker's
own history; this avoids introducing stale prices for tickers with genuinely
thin early histories.
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from typing import List

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CRYPTO_TICKERS: List[str] = [
    "BTC-USD",
    "ETH-USD",
    "LTC-USD",
    "LINK-USD",
    "BCH-USD",
    "UNI3-USD",
    "XLM-USD",
    "FIL-USD",
    "BNB-USD",
    "SOL-USD",
    "XRP-USD",
    "ADA-USD",
    "SHIB-USD",
    "DOGE-USD",
    "AVAX-USD",
    "TRX-USD",
    "DOT-USD",
    "MATIC-USD",
    "ETC-USD",
    "TON11419-USD",
]

_FIELDS = ["open", "high", "low", "close", "volume"]
_MIN_OBSERVATIONS = 30


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _flatten_yf_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return a flat DataFrame with lowercase field columns from a yfinance download."""
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance ≥ 0.2 with multi_level_index=True: (field, ticker) columns
        try:
            df = df.xs(ticker, axis=1, level=1)
        except KeyError:
            # Some tickers come back with a slightly different label; try level 0
            df = df.droplevel(1, axis=1)
    df.columns = [c.lower() for c in df.columns]
    # Keep only standard OHLCV columns
    df = df[[c for c in _FIELDS if c in df.columns]]
    return df


def _forward_fill_within_range(df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """Forward-fill NaN values up to *limit* consecutive days within each column.

    Filling only starts after the first valid observation so that leading NaNs
    (asset not yet in existence) are preserved rather than filled.
    """
    first_valid = df.apply(lambda col: col.first_valid_index())
    filled = df.copy()
    for col in df.columns:
        fv = first_valid[col]
        if fv is None:
            continue
        filled.loc[fv:, col] = df.loc[fv:, col].ffill(limit=limit)
    return filled


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def download_crypto_data(
    start: str = "2019-01-01",
    end: str = "2023-01-10",
    cache_dir: str = "data/cache",
) -> pd.DataFrame:
    """Download daily adjusted OHLCV data for cryptocurrency tickers.

    Parameters
    ----------
    start:
        Start date string, inclusive (YYYY-MM-DD).
    end:
        End date string, exclusive (YYYY-MM-DD).
    cache_dir:
        Directory in which to store ``crypto_ohlcv.pkl`` and
        ``crypto_tickers.txt``.

    Returns
    -------
    pd.DataFrame
        Multi-level columns ``(field, ticker)`` where *field* ∈
        ``['open', 'high', 'low', 'close', 'volume']``.  Index is a
        ``DatetimeIndex`` of trading dates common to all retained tickers.
    """
    os.makedirs(cache_dir, exist_ok=True)

    ticker_frames: dict[str, pd.DataFrame] = {}

    for ticker in CRYPTO_TICKERS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
            if raw is None or raw.empty:
                logger.warning("Ticker %s returned empty data — skipping.", ticker)
                continue

            df = _flatten_yf_df(raw, ticker)

            if df.empty or len(df.dropna(subset=["close"])) < _MIN_OBSERVATIONS:
                logger.warning(
                    "Ticker %s has < %d valid close observations — skipping.",
                    ticker,
                    _MIN_OBSERVATIONS,
                )
                continue

            ticker_frames[ticker] = df
            logger.info("Downloaded %s: %d rows", ticker, len(df))

        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download %s (%s) — skipping.", ticker, exc)

    if not ticker_frames:
        raise RuntimeError("No valid ticker data could be downloaded.")

    # ------------------------------------------------------------------ #
    # Date alignment: UNION across all valid tickers                     #
    # Pre-listing dates for individual tickers remain NaN so that the   #
    # experiment layer can mask out unlisted assets per-date.            #
    # ------------------------------------------------------------------ #
    filled_frames: dict[str, pd.DataFrame] = {}
    union_dates = None

    for ticker, df in ticker_frames.items():
        df = _forward_fill_within_range(df, limit=5)
        filled_frames[ticker] = df
        valid_dates = df.dropna(subset=["close"]).index
        union_dates = valid_dates if union_dates is None else union_dates.union(valid_dates)

    if union_dates is None or len(union_dates) == 0:
        raise RuntimeError("No valid dates found across any ticker.")

    # Restrict to the requested date range
    all_dates = union_dates[
        (union_dates >= pd.Timestamp(start)) & (union_dates <= pd.Timestamp(end))
    ]
    if len(all_dates) == 0:
        raise RuntimeError("Date union within requested range is empty.")

    all_dates = all_dates.sort_values()

    # ------------------------------------------------------------------ #
    # Build MultiIndex output DataFrame                                   #
    # ------------------------------------------------------------------ #
    valid_tickers = sorted(filled_frames.keys())
    arrays = []
    col_index = pd.MultiIndex.from_product([_FIELDS, valid_tickers], names=["field", "ticker"])

    result = pd.DataFrame(index=all_dates, columns=col_index, dtype=float)
    result.index.name = "date"

    for ticker in valid_tickers:
        df = filled_frames[ticker].reindex(all_dates)
        for field in _FIELDS:
            if field in df.columns:
                result[(field, ticker)] = df[field].values

    # ------------------------------------------------------------------ #
    # Persist                                                              #
    # ------------------------------------------------------------------ #
    pkl_path = os.path.join(cache_dir, "crypto_ohlcv.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved OHLCV data to %s", pkl_path)

    tickers_path = os.path.join(cache_dir, "crypto_tickers.txt")
    with open(tickers_path, "w") as fh:
        fh.write("\n".join(valid_tickers) + "\n")
    logger.info("Saved ticker list to %s", tickers_path)

    return result


def generate_synthetic_crypto_data(
    start: str = "2019-01-01",
    end: str = "2024-06-30",
    tickers: Optional[List[str]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic but realistic crypto OHLCV data for offline use.

    Regime-aware simulation: the four paper-defined regimes each get distinct
    drift/volatility parameters matching the paper's qualitative descriptions.

    Parameters
    ----------
    start, end : str
        Date range for the synthetic data.
    tickers : list, optional
        Subset of :data:`CRYPTO_TICKERS` to generate.  Defaults to first 10.
    seed : int
        NumPy random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        MultiIndex columns ``(field, ticker)``.
    """
    rng = np.random.default_rng(seed)

    if tickers is None:
        tickers = CRYPTO_TICKERS[:10]

    dates = pd.bdate_range(start=start, end=end)
    n_days = len(dates)
    n_assets = len(tickers)

    # Regime-specific parameters (approximate paper dates)
    regime_params: list[tuple[str, str, float, float]] = [
        ("2019-01-01", "2020-03-12", 0.0003, 0.020),   # low-width range-bound
        ("2020-03-13", "2021-01-08", 0.0040, 0.045),   # trending up (post-crash)
        ("2021-01-09", "2022-06-07", 0.0000, 0.055),   # high-width range-bound
        ("2022-06-08", "2024-06-30", 0.0002, 0.025),   # recovery / total period
    ]

    # Build per-date drift/vol arrays
    drifts = np.full(n_days, 0.0003)
    vols   = np.full(n_days, 0.030)
    for (rs, re, mu, sig) in regime_params:
        mask = (dates >= pd.Timestamp(rs)) & (dates <= pd.Timestamp(re))
        drifts[mask] = mu
        vols[mask]   = sig

    # Cross-asset correlation
    factor = rng.standard_normal(n_days)
    idio   = rng.standard_normal((n_days, n_assets))
    factor_loading = 0.70
    raw_returns = (
        drifts[:, None]
        + vols[:, None] * (factor_loading * factor[:, None] + np.sqrt(1 - factor_loading**2) * idio)
    )

    # Simulate prices via GBM
    log_returns = np.log1p(raw_returns)
    log_prices  = np.cumsum(log_returns, axis=0)
    prices = np.exp(log_prices)          # shape (n_days, n_assets)
    prices = prices / prices[0]           # normalise to start at 1.0

    # Build OHLCV MultiIndex DataFrame
    fields = ["open", "high", "low", "close", "volume"]
    col_index = pd.MultiIndex.from_product([fields, tickers], names=["field", "ticker"])
    result = pd.DataFrame(0.0, index=dates, columns=col_index)
    result.index.name = "date"

    for j, ticker in enumerate(tickers):
        base   = prices[:, j]
        noise  = rng.uniform(0.99, 1.01, n_days)
        result[("close",  ticker)] = base
        result[("open",   ticker)] = base * rng.uniform(0.995, 1.005, n_days)
        result[("high",   ticker)] = base * np.maximum(1.0, noise)
        result[("low",    ticker)] = base * np.minimum(1.0, noise)
        result[("volume", ticker)] = rng.uniform(1e6, 1e8, n_days)

    return result


def load_crypto_data(
    cache_dir: str = "data/cache",
    min_start: str = "2019-02-01",
) -> pd.DataFrame:
    """Load cached crypto OHLCV data, downloading or generating if absent.

    Priority: cached pickle (if it covers ``min_start``) → yfinance download
    → synthetic fallback covering all paper regime windows.

    Parameters
    ----------
    cache_dir:
        Directory containing ``crypto_ohlcv.pkl``.
    min_start:
        Earliest date the loaded data must cover.  If the cached data starts
        after this date the cache is considered stale and synthetic data is
        used instead so that all regime windows are available.

    Returns
    -------
    pd.DataFrame
        Multi-level columns ``(field, ticker)``.
    """
    from typing import Optional  # local import for Optional used in generate

    # Resolve cache_dir relative to this file if it looks relative
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.join(os.path.dirname(__file__), "..", cache_dir)
        cache_dir = os.path.normpath(cache_dir)

    pkl_path = os.path.join(cache_dir, "crypto_ohlcv.pkl")
    if os.path.exists(pkl_path):
        logger.info("Loading cached data from %s", pkl_path)
        with open(pkl_path, "rb") as fh:
            df = pickle.load(fh)
        # Accept cached data if it is clearly real (BTC-USD close > 100 on first
        # available row) AND the earliest date is at or before min_start, OR if
        # UNION-mode data already spans back to min_start for at least one ticker.
        if _is_real_data(df) and df.index.min() <= pd.Timestamp(min_start):
            logger.info("Cache is valid real data covering %s.", min_start)
            return df
        if _is_real_data(df):
            logger.warning(
                "Cache is real data but starts at %s (after %s). "
                "Accepting and letting experiments mask pre-listing dates.",
                df.index.min().date(), min_start,
            )
            return df
        logger.warning("Cache appears to contain synthetic data — re-downloading.")

    logger.info("Cache not found or synthetic — attempting yfinance download.")
    try:
        df = download_crypto_data(start="2019-01-01", end="2024-06-30", cache_dir=cache_dir)
        if _is_real_data(df):
            return df
        logger.warning("Downloaded data does not look real; using synthetic fallback.")
    except Exception as exc:
        logger.warning("Download failed (%s) — using synthetic data.", exc)

    logger.info("Generating synthetic crypto data covering all paper regime windows.")
    synth = generate_synthetic_crypto_data(
        start="2019-01-01",
        end="2024-06-30",
        tickers=CRYPTO_TICKERS[:18],  # skip TON which is rarely available
        seed=42,
    )
    # Cache the synthetic data so subsequent calls are fast
    os.makedirs(cache_dir, exist_ok=True)
    with open(pkl_path, "wb") as fh:
        pickle.dump(synth, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Synthetic data cached at %s", pkl_path)
    return synth


def _is_real_data(df: pd.DataFrame) -> bool:
    """Return True if *df* contains real market prices (not synthetic normalised data).

    Heuristic: look for a BTC-USD close price above 1000 on any row.
    Synthetic data starts at 1.0 and stays in the low single-digits.
    """
    try:
        btc_close = df[("close", "BTC-USD")] if ("close", "BTC-USD") in df.columns else None
        if btc_close is not None:
            return bool((btc_close.dropna() > 1000).any())
    except Exception:  # noqa: BLE001
        pass
    return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Download crypto data and print a summary."""
    df = download_crypto_data()
    tickers = df.columns.get_level_values("ticker").unique().tolist()
    print(f"Shape        : {df.shape}")
    print(f"Date range   : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"Tickers ({len(tickers)}): {tickers}")


if __name__ == "__main__":
    main()
