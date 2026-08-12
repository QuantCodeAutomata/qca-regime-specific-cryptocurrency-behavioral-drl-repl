"""
Download DJIA constituent data and build a dynamic universe mask.

Constituent history is hardcoded from publicly documented DJIA changes between
2008 and 2024.  Change dates are approximate (within a few days of the actual
announcement) and the mapping is intended for research use rather than
production-grade index replication.

Ticker note on RTX/UTX: United Technologies (UTX) merged with Raytheon in
April 2020 and the combined entity trades as RTX.  Yahoo Finance serves the
full United Technologies history under the RTX ticker, so we use RTX throughout
the constituent lists for consistency.

The "biased" fixed set (DJIA_TICKERS_DEC_2019) is the December 2019 snapshot
of 30 constituents as documented by S&P Dow Jones Indices.
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# December 2019 DJIA fixed set (30 constituents)
# RTX represents United Technologies Corp (UTX), which became Raytheon
# Technologies after its April 2020 merger; Yahoo Finance serves pre-merger
# UTX history under the RTX ticker.
# ---------------------------------------------------------------------------

DJIA_TICKERS_DEC_2019: List[str] = [
    "AAPL", "AXP", "BA",   "CAT",  "CSCO", "CVX",  "DOW",  "GS",
    "HD",   "IBM", "INTC", "JNJ",  "JPM",  "KO",   "MCD",  "MMM",
    "MRK",  "MSFT","NKE",  "PFE",  "PG",   "RTX",  "TRV",  "UNH",
    "V",    "VZ",  "WBA",  "WMT",  "XOM",  "DIS",
]

# ---------------------------------------------------------------------------
# Constituent history
# ---------------------------------------------------------------------------

# Approximate DJIA constituents on 2008-01-01.
# BAC (Bank of America) was included as the 30th member; this approximation
# reflects that BAC featured in the index during the 2008-09 crisis period.
# RTX is used in place of UTX (see module docstring).
_DJIA_INITIAL_2008: Set[str] = {
    "AA",   "AIG",  "AXP",  "BA",   "BAC",  "C",    "CAT",  "CVX",
    "DD",   "DIS",  "GE",   "GM",   "HD",   "HPQ",  "IBM",  "INTC",
    "JNJ",  "JPM",  "KO",   "MCD",  "MMM",  "MRK",  "MSFT", "PFE",
    "PG",   "RTX",  "T",    "VZ",   "WMT",  "XOM",
}

# Chronological list of (effective_date, {added}, {removed}) tuples.
# Sources: S&P Dow Jones Indices press releases and Wikipedia DJIA history.
_DJIA_CHANGES: List[tuple[str, Set[str], Set[str]]] = [
    # Sep 2008: AIG removed at height of financial crisis; Kraft Foods added
    ("2008-09-22", {"KFT"},          {"AIG"}),
    # Jun 2009: GM files Chapter 11; Citigroup delisted; Cisco & Travelers added
    ("2009-06-08", {"CSCO", "TRV"}, {"C", "GM"}),
    # Sep 2012: Kraft Foods (KFT) spun into Mondelez; UnitedHealth Group added
    ("2012-09-24", {"UNH"},          {"KFT"}),
    # Sep 2013: Alcoa, Bank of America, HP removed; Goldman Sachs, Nike, Visa added
    ("2013-09-23", {"GS", "NKE", "V"}, {"AA", "BAC", "HPQ"}),
    # Mar 2015: AT&T replaced by Apple
    ("2015-03-19", {"AAPL"},         {"T"}),
    # Jun 2018: General Electric (last founding member) replaced by Walgreens
    ("2018-06-26", {"WBA"},          {"GE"}),
    # Apr 2019: DowDuPont separation; "Dow Inc." (DOW) replaced DuPont (DD)
    ("2019-04-02", {"DOW"},          {"DD"}),
    # Aug 2020: ExxonMobil, Pfizer, Raytheon replaced by Salesforce, Amgen, Honeywell
    ("2020-08-31", {"CRM", "AMGN", "HON"}, {"XOM", "PFE", "RTX"}),
    # Feb 2024: Amazon added; Walgreens removed
    ("2024-02-26", {"AMZN"},         {"WBA"}),
]

# Derived: all tickers that ever appeared in the DJIA across 2008-2024
_ALL_EVER_TICKERS: List[str] = sorted(
    _DJIA_INITIAL_2008
    | {t for _, added, _ in _DJIA_CHANGES for t in added}
)

# Human-readable mapping of approximate active windows (for documentation)
DJIA_CONSTITUENTS_2008_2024: Dict[str, Dict[str, str]] = {
    "2008-01-01": {"note": "Initial 2008 set", "tickers": sorted(_DJIA_INITIAL_2008)},
    "2008-09-22": {"note": "KFT in, AIG out"},
    "2009-06-08": {"note": "CSCO, TRV in; C, GM out"},
    "2012-09-24": {"note": "UNH in; KFT out"},
    "2013-09-23": {"note": "GS, NKE, V in; AA, BAC, HPQ out"},
    "2015-03-19": {"note": "AAPL in; T out"},
    "2018-06-26": {"note": "WBA in; GE out"},
    "2019-04-02": {"note": "DOW in; DD out"},
    "2020-08-31": {"note": "CRM, AMGN, HON in; XOM, PFE, RTX out"},
    "2024-02-26": {"note": "AMZN in; WBA out"},
}


# ---------------------------------------------------------------------------
# Public API — universe queries
# ---------------------------------------------------------------------------


def get_djia_universe(date: pd.Timestamp) -> List[str]:
    """Return the list of DJIA tickers that were active on *date*.

    Parameters
    ----------
    date:
        The query date.

    Returns
    -------
    List[str]
        Sorted list of ticker symbols.
    """
    universe: Set[str] = set(_DJIA_INITIAL_2008)
    for change_date_str, added, removed in _DJIA_CHANGES:
        change_date = pd.Timestamp(change_date_str)
        if change_date <= date:
            universe |= added
            universe -= removed
        else:
            break
    return sorted(universe)


def build_dynamic_universe_mask(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Build a boolean membership mask for the dynamic DJIA universe.

    Parameters
    ----------
    dates:
        DatetimeIndex of trading dates to evaluate.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame with *index=dates* and *columns=all_ever_tickers*.
        A cell is ``True`` if the ticker was a DJIA constituent on that date.
    """
    all_tickers = _ALL_EVER_TICKERS
    mask = pd.DataFrame(False, index=dates, columns=all_tickers)

    # Precompute change timestamps
    changes = [
        (pd.Timestamp(d), added, removed)
        for d, added, removed in _DJIA_CHANGES
    ]

    current: Set[str] = set(_DJIA_INITIAL_2008)
    change_idx = 0

    for date in dates:
        # Apply any changes that took effect on or before this date
        while change_idx < len(changes) and changes[change_idx][0] <= date:
            _, added, removed = changes[change_idx]
            current |= added
            current -= removed
            change_idx += 1
        for ticker in current:
            if ticker in mask.columns:
                mask.at[date, ticker] = True

    return mask


# ---------------------------------------------------------------------------
# Public API — data download / load
# ---------------------------------------------------------------------------


def download_djia_data(
    start: str = "2008-01-01",
    end: str = "2024-06-30",
    cache_dir: str = "data/cache",
) -> pd.DataFrame:
    """Download daily adjusted OHLCV data for all ever-DJIA tickers.

    Parameters
    ----------
    start:
        Start date string, inclusive (YYYY-MM-DD).
    end:
        End date string, exclusive (YYYY-MM-DD).
    cache_dir:
        Directory for the cache file ``djia_ohlcv.pkl``.

    Returns
    -------
    pd.DataFrame
        MultiIndex columns ``(field, ticker)`` where *field* ∈
        ``['open', 'high', 'low', 'close', 'volume']``.
    """
    os.makedirs(cache_dir, exist_ok=True)

    fields = ["open", "high", "low", "close", "volume"]
    ticker_frames: dict[str, pd.DataFrame] = {}

    for ticker in _ALL_EVER_TICKERS:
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

            # Normalise multi-level columns produced by newer yfinance versions
            if isinstance(raw.columns, pd.MultiIndex):
                try:
                    raw = raw.xs(ticker, axis=1, level=1)
                except KeyError:
                    raw = raw.droplevel(1, axis=1)

            raw.columns = [c.lower() for c in raw.columns]
            raw = raw[[c for c in fields if c in raw.columns]]

            if raw.empty or len(raw.dropna(subset=["close"])) < 30:
                logger.warning(
                    "Ticker %s has < 30 valid close prices — skipping.", ticker
                )
                continue

            ticker_frames[ticker] = raw
            logger.info("Downloaded %s: %d rows", ticker, len(raw))

        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to download %s (%s) — skipping.", ticker, exc)

    if not ticker_frames:
        raise RuntimeError("No valid DJIA ticker data could be downloaded.")

    # Collect union of all dates, then build MultiIndex output
    all_dates = sorted(
        set().union(*[set(df.index) for df in ticker_frames.values()])
    )
    all_dates_idx = pd.DatetimeIndex(all_dates)
    valid_tickers = sorted(ticker_frames.keys())

    col_index = pd.MultiIndex.from_product(
        [fields, valid_tickers], names=["field", "ticker"]
    )
    result = pd.DataFrame(index=all_dates_idx, columns=col_index, dtype=float)
    result.index.name = "date"

    for ticker in valid_tickers:
        df = ticker_frames[ticker].reindex(all_dates_idx)
        for field in fields:
            if field in df.columns:
                result[(field, ticker)] = df[field].values

    pkl_path = os.path.join(cache_dir, "djia_ohlcv.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved DJIA OHLCV data to %s", pkl_path)

    return result


def generate_synthetic_djia_data(
    start: str = "2008-01-01",
    end: str = "2024-06-30",
    tickers: Optional[List[str]] = None,
    seed: int = 123,
) -> pd.DataFrame:
    """Generate synthetic but realistic DJIA OHLCV data for offline use.

    Returns a MultiIndex DataFrame with the same structure as
    :func:`download_djia_data`, suitable as a drop-in replacement when network
    access is unavailable.

    Parameters
    ----------
    start, end : str
        Date range for the synthetic series.
    tickers : list, optional
        Tickers to include.  Defaults to :data:`DJIA_TICKERS_DEC_2019`.
    seed : int
        NumPy random seed.

    Returns
    -------
    pd.DataFrame
        MultiIndex columns ``(field, ticker)``.
    """
    rng = np.random.default_rng(seed)

    if tickers is None:
        tickers = list(DJIA_TICKERS_DEC_2019)

    dates = pd.bdate_range(start=start, end=end)
    n_days = len(dates)
    n_assets = len(tickers)

    # Market regimes: drift and vol by date window
    # Rough characterisation of 2008-2024 US equity landscape
    regime_params: List[tuple] = [
        ("2008-01-01", "2009-03-09",  -0.0020, 0.025),  # financial crisis
        ("2009-03-10", "2020-02-19",   0.0003, 0.010),  # long bull run
        ("2020-02-20", "2020-03-23",  -0.0040, 0.030),  # COVID crash
        ("2020-03-24", "2022-01-03",   0.0005, 0.013),  # recovery/bull
        ("2022-01-04", "2022-12-31",  -0.0003, 0.018),  # rate-hike bear
        ("2023-01-01", "2024-06-30",   0.0004, 0.011),  # recovery
    ]

    drifts = np.full(n_days, 0.0003)
    vols   = np.full(n_days, 0.010)
    for (rs, re, mu, sig) in regime_params:
        mask = (dates >= pd.Timestamp(rs)) & (dates <= pd.Timestamp(re))
        drifts[mask] = mu
        vols[mask]   = sig

    factor = rng.standard_normal(n_days)
    idio   = rng.standard_normal((n_days, n_assets))
    factor_loading = 0.65
    raw_returns = (
        drifts[:, None]
        + vols[:, None] * (factor_loading * factor[:, None]
                           + np.sqrt(1 - factor_loading**2) * idio)
    )

    log_prices = np.cumsum(np.log1p(raw_returns), axis=0)
    prices = np.exp(log_prices)
    prices = prices / prices[0]

    fields = ["open", "high", "low", "close", "volume"]
    col_index = pd.MultiIndex.from_product([fields, tickers], names=["field", "ticker"])
    result = pd.DataFrame(0.0, index=dates, columns=col_index)
    result.index.name = "date"

    for j, ticker in enumerate(tickers):
        base  = prices[:, j]
        noise = rng.uniform(0.995, 1.005, n_days)
        result[("close",  ticker)] = base
        result[("open",   ticker)] = base * rng.uniform(0.997, 1.003, n_days)
        result[("high",   ticker)] = base * np.maximum(1.0, noise)
        result[("low",    ticker)] = base * np.minimum(1.0, noise)
        result[("volume", ticker)] = rng.uniform(1e7, 5e8, n_days)

    return result


def load_djia_data(cache_dir: str = "data/cache") -> pd.DataFrame:
    """Load cached DJIA OHLCV data, downloading or generating if absent.

    Priority: cached pickle → yfinance download → synthetic fallback.

    Parameters
    ----------
    cache_dir:
        Directory containing ``djia_ohlcv.pkl``.

    Returns
    -------
    pd.DataFrame
        MultiIndex columns ``(field, ticker)``.
    """
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.join(os.path.dirname(__file__), "..", cache_dir)
        cache_dir = os.path.normpath(cache_dir)

    pkl_path = os.path.join(cache_dir, "djia_ohlcv.pkl")
    if os.path.exists(pkl_path):
        logger.info("Loading cached DJIA data from %s", pkl_path)
        with open(pkl_path, "rb") as fh:
            return pickle.load(fh)

    logger.info("Cache not found — attempting yfinance download.")
    try:
        return download_djia_data(cache_dir=cache_dir)
    except Exception as exc:
        logger.warning("Download failed (%s) — using synthetic DJIA data.", exc)
        return generate_synthetic_djia_data(tickers=list(_ALL_EVER_TICKERS))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Print a summary of the DJIA dynamic universe."""
    print(f"All ever-tickers ({len(_ALL_EVER_TICKERS)}): {_ALL_EVER_TICKERS}")
    print(f"\nDec-2019 fixed set ({len(DJIA_TICKERS_DEC_2019)}): {DJIA_TICKERS_DEC_2019}")

    sample_dates = pd.to_datetime(["2008-06-01", "2015-01-01", "2020-01-01", "2023-01-01"])
    print("\nUniverse snapshots:")
    for d in sample_dates:
        universe = get_djia_universe(d)
        print(f"  {d.date()}: {len(universe)} tickers — {universe}")

    print("\nBuilding dynamic universe mask for sample dates …")
    mask = build_dynamic_universe_mask(sample_dates)
    print(mask.to_string())


if __name__ == "__main__":
    main()
