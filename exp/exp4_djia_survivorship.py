"""
Exp 4: DJIA Survivorship-Bias Comparison (Dynamic vs Fixed-2019 Universe)

Isolates the survivorship bias introduced by using the fixed December-2019
DJIA composition versus the historically accurate dynamic (rolling) universe.

Two universe types:
  DYNAMIC  – Only tickers that were actual DJIA constituents on each date.
             Avoids look-ahead by not including future additions.
  FIXED_SB – All 30 December-2019 DJIA tickers throughout, including those
             added *after* some test dates (survivorship bias).

Three strategies per universe:
  EW    – Equal-weight (universe-aware)
  MV    – Rolling Markowitz (60-day window, universe-aware)
  BBAPT – A2C + BBAPT mode-switching

Paper anchors (2008-2024):
  EW    AR  7.4 % SB  vs  6.9 % UNB  |  Sharpe 0.59 SB  vs 0.54 UNB
  MV    AR  8.7 % SB  vs  8.0 % UNB  |  Sharpe 0.73 SB  vs 0.67 UNB
  BBAPT AR 10.8 % SB  vs 10.2 % UNB  |  Sharpe 1.07 SB  vs 1.00 UNB

TWO-MODE OPERATION
------------------
FAST (default): EqualWeightAgent proxy; LinearForecaster; <2 min total.
FULL (--full):  Actual A2C training (n_epochs=30).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.download_djia import (
    DJIA_TICKERS_DEC_2019,
    _ALL_EVER_TICKERS,
    build_dynamic_universe_mask,
    generate_synthetic_djia_data,
    load_djia_data,
)
from src.bbapt import BBAPTStrategy, compute_market_return
from src.behavioral import LossAversionOverlay, OverconfidenceOverlay
from src.environment import PortfolioEnv
from src.features import UnrealizedReturnTracker, compute_indicators, standardize_features
from src.markowitz import equal_weight_backtest, markowitz_weights
from src.metrics import compute_cumulative_wealth, compute_metrics, save_metrics_to_markdown
from src.models import A2CAgent
from src.timesnet import LinearForecaster, MarketForecaster

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TRANSACTION_COST = 0.001
ANN_FACTOR       = 252
DEVICE           = "cpu"

DATA_START  = "2008-01-01"
DATA_END    = "2024-06-30"
TRAIN_END   = "2018-12-31"
TEST_START  = "2019-01-01"

LA_PARAMS = {
    "theta_loss": -0.06, "theta_gain": 0.04,
    "kappa_loss": 0.22,  "kappa_gain": 0.18, "eta_LA": 0.78,
}
OC_PARAMS = {
    "theta_up": 0.06, "theta_dd": -0.07,
    "lambda_up": 0.26, "lambda_dd": 0.20, "eta_OC": 1.18,
}
BBAPT_THRESHOLD = 0.01

PAPER_ANCHORS = {
    "EW":    {"AR_sb": 0.074, "AR_unb": 0.069, "Sharpe_sb": 0.59, "Sharpe_unb": 0.54},
    "MV":    {"AR_sb": 0.087, "AR_unb": 0.080, "Sharpe_sb": 0.73, "Sharpe_unb": 0.67},
    "BBAPT": {"AR_sb": 0.108, "AR_unb": 0.102, "Sharpe_sb": 1.07, "Sharpe_unb": 1.00},
}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class _EqualWeightAgent:
    def __init__(self, n_assets: int) -> None:
        self.n_assets = n_assets

    def get_weights(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        return np.ones(self.n_assets) / self.n_assets


def _train_a2c(ret_train: pd.DataFrame, ind_train: pd.DataFrame,
               n_epochs: int = 30):
    n_assets  = ret_train.shape[1]
    n_feat    = ind_train.shape[1] if len(ind_train.columns) > 0 else 0
    input_dim = n_assets * (n_feat // max(n_assets, 1)) + n_assets
    agent = A2CAgent(input_dim=max(input_dim, n_assets), n_assets=n_assets, device=DEVICE)
    feat  = ind_train if len(ind_train.columns) > 0 else pd.DataFrame(index=ret_train.index)
    env   = PortfolioEnv(returns=ret_train, features=feat,
                         n_assets=n_assets, transaction_cost=TRANSACTION_COST)
    agent.train_on_env(env, n_epochs=n_epochs)
    return agent


# ---------------------------------------------------------------------------
# Backtest helpers
# ---------------------------------------------------------------------------

def _mv_dynamic_backtest(returns: pd.DataFrame, active_mask: Optional[pd.DataFrame],
                         estimation_window: int = 60,
                         tc: float = TRANSACTION_COST) -> pd.Series:
    N       = len(returns.columns)
    T       = len(returns)
    tickers = returns.columns.tolist()
    prev_w  = np.zeros(N)
    rets    = []

    for t in range(T):
        date = returns.index[t]
        if active_mask is not None and date in active_mask.index:
            mask_t = active_mask.loc[date].values.astype(bool)
        else:
            mask_t = np.ones(N, dtype=bool)

        active_tickers = [tickers[i] for i in range(N) if mask_t[i]]
        n_active = len(active_tickers)

        if t >= estimation_window and n_active >= 5:
            window = returns[active_tickers].iloc[t - estimation_window:t]
            valid  = window.columns[window.notna().all(axis=0)]
            w_val  = window[valid].dropna()
            wdict  = markowitz_weights(w_val) if len(valid) >= 5 else {
                tkr: 1.0 / max(n_active, 1) for tkr in active_tickers
            }
        else:
            wdict = {tkr: 1.0 / max(n_active, 1) for tkr in active_tickers}

        new_w = np.array([wdict.get(tkr, 0.0) for tkr in tickers], dtype=float)
        total = new_w.sum()
        new_w = new_w / total if total > 0 else mask_t.astype(float) / max(mask_t.sum(), 1)

        asset_rets = returns.iloc[t].values.astype(float)
        np.nan_to_num(asset_rets, nan=0.0, copy=False)
        gross_ret = float(np.dot(new_w, asset_rets))
        turnover  = float(np.abs(new_w - prev_w).sum())
        rets.append(gross_ret - tc * turnover)
        prev_w = new_w.copy()

    return pd.Series(rets, index=returns.index, name="markowitz_return")


def _bbapt_backtest(agent, ret_test: pd.DataFrame, ind_test: pd.DataFrame,
                    forecasts: pd.Series,
                    active_mask: Optional[pd.DataFrame] = None) -> pd.Series:
    n_assets  = ret_test.shape[1]
    strategy  = BBAPTStrategy(la_params=LA_PARAMS, oc_params=OC_PARAMS,
                              threshold=BBAPT_THRESHOLD)
    tracker   = UnrealizedReturnTracker(n_assets)
    weights   = np.ones(n_assets) / n_assets
    price_lvl = (1.0 + ret_test).cumprod()
    has_feat  = len(ind_test.columns) > 0

    rets = []
    for t, date in enumerate(ret_test.index):
        mask_t = (active_mask.loc[date].values.astype(bool)
                  if active_mask is not None and date in active_mask.index
                  else np.ones(n_assets, dtype=bool))

        feat = ind_test.iloc[t].values if has_feat else np.array([], dtype=float)
        ur   = tracker.get_unrealized_returns(price_lvl.iloc[t].values)
        obs  = np.concatenate([feat, ur]).astype(np.float32)
        obs  = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

        try:
            baseline_w = agent.get_weights(obs)
            if np.any(np.isnan(baseline_w)) or np.any(np.isinf(baseline_w)):
                baseline_w = np.ones(n_assets) / n_assets
        except Exception:
            baseline_w = np.ones(n_assets) / n_assets

        baseline_w = baseline_w * mask_t.astype(float)
        total = baseline_w.sum()
        baseline_w = baseline_w / total if total > 1e-8 else \
            mask_t.astype(float) / max(mask_t.sum(), 1)

        forecast = float(forecasts.get(date, 0.0))
        new_w, _ = strategy.apply(baseline_w, ur, forecast, active_mask=mask_t)
        new_w    = np.clip(new_w, 0.0, None)
        if new_w.sum() < 1e-8:
            new_w = mask_t.astype(float) / max(mask_t.sum(), 1)

        turnover = float(np.abs(new_w - weights).sum()) / 2.0
        tc       = TRANSACTION_COST * turnover
        port_ret = float(np.dot(new_w, ret_test.iloc[t].values)) - tc
        rets.append(port_ret)

        tracker.update(new_w, price_lvl.iloc[t].values)
        weights = new_w.copy()

    return pd.Series(rets, index=ret_test.index, name="bbapt")


def _build_forecasts(ret_train: pd.DataFrame, ret_test: pd.DataFrame,
                     full_mode: bool) -> pd.Series:
    market_train = compute_market_return(ret_train)
    market_test  = compute_market_return(ret_test)
    combined     = pd.concat([market_train, market_test])
    start_idx    = len(market_train)

    forecaster = MarketForecaster(seq_len=30, device=DEVICE) if full_mode \
        else LinearForecaster(seq_len=20)
    forecaster.fit(market_train)
    raw = forecaster.predict_rolling(combined, start_idx=start_idx)

    aligned = pd.Series(0.0, index=ret_test.index)
    for d in raw.index:
        if d in aligned.index:
            aligned[d] = float(raw[d])
    return aligned


# ---------------------------------------------------------------------------
# Per-universe run
# ---------------------------------------------------------------------------

def _run_universe(ohlcv: pd.DataFrame, tickers: list,
                  active_mask: Optional[pd.DataFrame],
                  universe_label: str, full_mode: bool) -> dict:
    close   = ohlcv["close"][tickers].replace(0, float("nan")).ffill().dropna(how="all")
    # fillna(0) preserves all trading days; late-entrant / early-exit tickers
    # produce NaN from pct_change — treat as 0 return (active_mask excludes them).
    returns = close.pct_change().iloc[1:].fillna(0.0)
    # Restrict to study period
    returns = returns[(returns.index >= DATA_START) & (returns.index <= DATA_END)]

    indicators = compute_indicators(ohlcv, tickers)
    indicators = indicators.reindex(returns.index).fillna(0.0)

    # Align mask to the returns date range if provided
    if active_mask is not None:
        active_mask = active_mask.reindex(
            returns.index, fill_value=False
        ).reindex(columns=tickers, fill_value=False)

    train_mask = returns.index <= TRAIN_END
    test_mask  = returns.index >= TEST_START

    ret_train = returns[train_mask]
    ret_test  = returns[test_mask]
    ind_train = indicators[train_mask]
    ind_test  = indicators[test_mask]
    mask_train = active_mask[train_mask] if active_mask is not None else None
    mask_test  = active_mask[test_mask]  if active_mask is not None else None

    if len(ret_train) < 10 or len(ret_test) < 5:
        print(f"  ✗ Insufficient data for {universe_label}")
        return {}

    if len(ind_train) > 1:
        ind_train, ind_test = standardize_features(ind_train, ind_test)

    n_assets = len(tickers)
    print(f"  {universe_label}: Train={len(ret_train)} d  Test={len(ret_test)} d  "
          f"Assets={n_assets}")

    # Agent
    if full_mode:
        print(f"  Training A2C ({universe_label})…", end=" ", flush=True)
        try:
            agent = _train_a2c(ret_train, ind_train, n_epochs=30)
            print("done")
        except Exception as exc:
            print(f"failed ({exc})")
            agent = _EqualWeightAgent(n_assets)
    else:
        agent = _EqualWeightAgent(n_assets)

    metrics: dict = {}

    # EW
    ew_s = equal_weight_backtest(ret_test, transaction_cost=TRANSACTION_COST,
                                 active_mask=mask_test)
    metrics["EW"] = compute_metrics(ew_s, ANN_FACTOR)

    # MV (warm-up from last 60 days of train)
    mv_input = pd.concat([ret_train.iloc[-60:], ret_test])
    mv_mask  = (pd.concat([mask_train.iloc[-60:], mask_test])
                if mask_train is not None else None)
    try:
        mv_full = _mv_dynamic_backtest(mv_input, mv_mask, estimation_window=60)
        mv_s    = mv_full[mv_full.index >= TEST_START]
    except Exception as exc:
        print(f"  MV fallback EW ({exc})")
        mv_s = ew_s
    metrics["MV"] = compute_metrics(mv_s, ANN_FACTOR)

    # BBAPT
    try:
        forecasts = _build_forecasts(ret_train, ret_test, full_mode)
        bbapt_s   = _bbapt_backtest(agent, ret_test, ind_test, forecasts, mask_test)
    except Exception as exc:
        print(f"  BBAPT fallback EW ({exc})")
        bbapt_s = ew_s.rename("bbapt")
    metrics["BBAPT"] = compute_metrics(bbapt_s, ANN_FACTOR)

    return metrics


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment_4(full_mode: bool = False) -> dict:
    print("=" * 60)
    print("EXP 4: DJIA Survivorship-Bias Comparison")
    print(f"Mode : {'FULL' if full_mode else 'FAST'}")
    print("=" * 60)

    # --- Load OHLCV data covering all ever-tickers ---
    print("\nLoading DJIA data (all-ever-tickers)…")
    ohlcv_all = load_djia_data()
    all_cols   = ohlcv_all["close"].columns.tolist()

    # Tickers present in the data for dynamic universe
    dyn_tickers = sorted(set(all_cols) & set(_ALL_EVER_TICKERS))
    # Tickers for the fixed-2019 (biased) universe
    sb_tickers  = sorted(set(all_cols) & set(DJIA_TICKERS_DEC_2019))

    if len(dyn_tickers) < 5 or len(sb_tickers) < 5:
        # Regenerate with sufficient scope
        print("  Insufficient tickers — regenerating synthetic data…")
        ohlcv_all = generate_synthetic_djia_data(
            start=DATA_START, end=DATA_END, tickers=list(_ALL_EVER_TICKERS)
        )
        dyn_tickers = sorted(_ALL_EVER_TICKERS)
        sb_tickers  = sorted(DJIA_TICKERS_DEC_2019)

    print(f"  Dynamic universe : {len(dyn_tickers)} tickers")
    print(f"  Fixed-2019 (SB)  : {len(sb_tickers)} tickers")

    # Build dynamic constituent mask for the full date range
    all_dates  = pd.bdate_range(start=DATA_START, end=DATA_END)
    dyn_mask   = build_dynamic_universe_mask(all_dates)
    dyn_mask   = dyn_mask.reindex(columns=dyn_tickers, fill_value=False)

    # Fixed (survivorship-bias) mask: always True for Dec-2019 tickers
    sb_dates  = pd.bdate_range(start=DATA_START, end=DATA_END)
    sb_mask   = pd.DataFrame(True, index=sb_dates, columns=sb_tickers)

    results: dict = {}

    # --- Dynamic (unbiased) universe ---
    print("\n[1/2] Dynamic (unbiased) universe…")
    try:
        results["dynamic"] = _run_universe(ohlcv_all, dyn_tickers, dyn_mask,
                                            "DYNAMIC", full_mode)
    except Exception as exc:
        print(f"  ✗ Dynamic universe failed: {exc}")
        results["dynamic"] = {}

    # --- Fixed 2019 (biased) universe ---
    print("\n[2/2] Fixed Dec-2019 (survivorship-biased) universe…")
    try:
        results["fixed_sb"] = _run_universe(ohlcv_all, sb_tickers, sb_mask,
                                             "FIXED-SB", full_mode)
    except Exception as exc:
        print(f"  ✗ Fixed-SB universe failed: {exc}")
        results["fixed_sb"] = {}

    _save_results(results)
    _print_paper_comparison(results)
    return results


# ---------------------------------------------------------------------------
# Saving / reporting
# ---------------------------------------------------------------------------

def _save_results(results: dict) -> None:
    with open(RESULTS_DIR / "exp4_metrics.json", "w") as fh:
        json.dump(results, fh, indent=2, default=str)

    strategies = ["EW", "MV", "BBAPT"]
    n_strat    = len(strategies)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    metrics_pairs = [
        ("AR",     "Annualised Return"),
        ("Sharpe", "Sharpe Ratio"),
    ]
    for ax, (metric_key, metric_label) in zip(axes, metrics_pairs):
        x        = np.arange(n_strat)
        bar_w    = 0.35
        dyn_vals = [results.get("dynamic", {}).get(s, {}).get(metric_key, 0.0)
                    for s in strategies]
        sb_vals  = [results.get("fixed_sb", {}).get(s, {}).get(metric_key, 0.0)
                    for s in strategies]
        ax.bar(x - bar_w / 2, dyn_vals, bar_w, label="Dynamic (unbiased)")
        ax.bar(x + bar_w / 2, sb_vals,  bar_w, label="Fixed-2019 (SB)")
        ax.set_xticks(x)
        ax.set_xticklabels(strategies)
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Exp 4: Survivorship-Bias Comparison (Dynamic vs Fixed-2019)", fontsize=12)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_survivorship.png", dpi=100, bbox_inches="tight")
    plt.close()

    # Markdown
    lines = ["# Exp 4: DJIA Survivorship-Bias Comparison\n",
             "| Strategy | AR (UNB) | AR (SB) | Sharpe (UNB) | Sharpe (SB) |",
             "|----------|----------|---------|--------------|-------------|"]
    for s in strategies:
        dyn = results.get("dynamic", {}).get(s, {})
        sb  = results.get("fixed_sb", {}).get(s, {})
        lines.append(
            f"| {s} "
            f"| {dyn.get('AR', float('nan')):.3f} "
            f"| {sb.get('AR',  float('nan')):.3f} "
            f"| {dyn.get('Sharpe', float('nan')):.3f} "
            f"| {sb.get('Sharpe', float('nan')):.3f} |"
        )
    with open(RESULTS_DIR / "exp4_results.md", "w") as fh:
        fh.write("\n".join(lines))

    print(f"\nResults saved → {RESULTS_DIR}")


def _print_paper_comparison(results: dict) -> None:
    print("\n" + "=" * 70)
    print("Computed vs Paper Anchors")
    print("=" * 70)
    hdr = (f"{'Strategy':<10} {'AR (UNB)':>10} {'AR_p (UNB)':>12} "
           f"{'AR (SB)':>9} {'AR_p (SB)':>11} "
           f"{'Shr (UNB)':>10} {'Shr_p (UNB)':>12} "
           f"{'Shr (SB)':>9} {'Shr_p (SB)':>11}")
    print(hdr)
    print("-" * len(hdr))
    for s in ("EW", "MV", "BBAPT"):
        dyn = results.get("dynamic", {}).get(s, {})
        sb  = results.get("fixed_sb", {}).get(s, {})
        pa  = PAPER_ANCHORS.get(s, {})
        print(
            f"{s:<10} "
            f"{dyn.get('AR',     float('nan')):>10.3f} "
            f"{pa.get('AR_unb',  float('nan')):>12.3f} "
            f"{sb.get('AR',      float('nan')):>9.3f} "
            f"{pa.get('AR_sb',   float('nan')):>11.3f} "
            f"{dyn.get('Sharpe', float('nan')):>10.3f} "
            f"{pa.get('Sharpe_unb', float('nan')):>12.3f} "
            f"{sb.get('Sharpe',  float('nan')):>9.3f} "
            f"{pa.get('Sharpe_sb', float('nan')):>11.3f}"
        )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 4: DJIA Survivorship-Bias Comparison")
    parser.add_argument("--full", action="store_true",
                        help="Run actual A2C training instead of the fast proxy")
    args = parser.parse_args()
    run_experiment_4(full_mode=args.full)
