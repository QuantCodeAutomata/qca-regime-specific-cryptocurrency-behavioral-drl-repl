"""
Exp 3: DJIA Dynamic-Universe Behavioral RL (2008-2019 and 2008-2024)

Compares six strategies on the DJIA with a time-varying constituent universe:
  EW    – Equal-weight (universe-aware)
  MV    – Rolling Markowitz (universe-aware)
  RL-N  – Neutral A2C agent
  LA    – A2C + Loss-Aversion overlay
  OC    – A2C + Overconfidence overlay
  BBAPT – A2C + BBAPT mode-switching

Paper targets (original 2008-2019):
  EW    Sharpe=0.58  |  MV=0.71  |  RL-N=0.92  |  LA=0.98  |  OC=0.85  |  BBAPT=1.04

Paper targets (extended 2008-2024):
  EW    Sharpe=0.54  |  MV=0.67  |  RL-N=0.88  |  LA=0.95  |  OC=0.79  |  BBAPT=1.00

TWO-MODE OPERATION
------------------
FAST (default): EqualWeightAgent proxy; LinearForecaster; <3 min total.
FULL (--full):  Actual A2C training (n_epochs=30) for both periods.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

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

# Behavioral overlay defaults (equity-tuned: smaller thresholds)
LA_PARAMS = {
    "theta_loss": -0.06, "theta_gain": 0.04,
    "kappa_loss": 0.22,  "kappa_gain": 0.18, "eta_LA": 0.78,
}
OC_PARAMS = {
    "theta_up": 0.06, "theta_dd": -0.07,
    "lambda_up": 0.26, "lambda_dd": 0.20, "eta_OC": 1.18,
}
BBAPT_THRESHOLD = 0.01  # 1 % for equities (lower than crypto 1.5 %)

STUDY_PERIODS = {
    "original_2008_2019": {
        "data_start": "2008-01-01", "data_end": "2019-12-31",
        "train_end":  "2014-12-31", "test_start": "2015-01-01",
        "paper_targets": {
            "EW": 0.58, "MV": 0.71, "RL-N": 0.92,
            "LA": 0.98, "OC": 0.85, "BBAPT": 1.04,
        },
    },
    "extended_2008_2024": {
        "data_start": "2008-01-01", "data_end": "2024-06-30",
        "train_end":  "2018-12-31", "test_start": "2019-01-01",
        "paper_targets": {
            "EW": 0.54, "MV": 0.67, "RL-N": 0.88,
            "LA": 0.95, "OC": 0.79, "BBAPT": 1.00,
        },
    },
}


# ---------------------------------------------------------------------------
# Agent helpers
# ---------------------------------------------------------------------------

class _EqualWeightAgent:
    def __init__(self, n_assets: int) -> None:
        self.n_assets = n_assets

    def get_weights(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        return np.ones(self.n_assets) / self.n_assets


def _train_a2c(ret_train: pd.DataFrame, ind_train: pd.DataFrame,
               active_mask_train: Optional[pd.DataFrame], n_epochs: int = 30):
    n_assets   = ret_train.shape[1]
    n_features = ind_train.shape[1] if len(ind_train.columns) > 0 else 0
    input_dim  = n_assets * (n_features // max(n_assets, 1)) + n_assets
    agent = A2CAgent(input_dim=max(input_dim, n_assets), n_assets=n_assets, device=DEVICE)

    feat = ind_train if len(ind_train.columns) > 0 else pd.DataFrame(index=ret_train.index)
    mask = active_mask_train.values.astype(bool) if active_mask_train is not None else None
    env  = PortfolioEnv(returns=ret_train, features=feat, n_assets=n_assets,
                        transaction_cost=TRANSACTION_COST, active_mask=mask)
    agent.train_on_env(env, n_epochs=n_epochs)
    return agent


# ---------------------------------------------------------------------------
# Backtest helpers
# ---------------------------------------------------------------------------

def _rl_backtest(agent, mode: str, ret_test: pd.DataFrame, ind_test: pd.DataFrame,
                 active_mask: Optional[pd.DataFrame] = None) -> pd.Series:
    n_assets   = ret_test.shape[1]
    la_overlay = LossAversionOverlay(**LA_PARAMS)
    oc_overlay = OverconfidenceOverlay(**OC_PARAMS)
    tracker    = UnrealizedReturnTracker(n_assets)
    weights    = np.ones(n_assets) / n_assets
    price_lvl  = (1.0 + ret_test).cumprod()
    has_feat   = len(ind_test.columns) > 0

    rets = []
    for t, date in enumerate(ret_test.index):
        # Active mask for this day
        if active_mask is not None and date in active_mask.index:
            mask_t = active_mask.loc[date].values.astype(bool)
        else:
            mask_t = np.ones(n_assets, dtype=bool)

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

        # Zero out inactive assets
        baseline_w = baseline_w * mask_t.astype(float)
        total = baseline_w.sum()
        if total > 1e-8:
            baseline_w /= total
        else:
            baseline_w = mask_t.astype(float) / max(mask_t.sum(), 1)

        if mode == "loss_aversion":
            new_w = la_overlay.apply(baseline_w, ur, active_mask=mask_t)
        elif mode == "overconfidence":
            new_w = oc_overlay.apply(baseline_w, ur, active_mask=mask_t)
        else:
            new_w = baseline_w

        new_w = np.clip(new_w, 0.0, None)
        if new_w.sum() < 1e-8:
            new_w = mask_t.astype(float) / max(mask_t.sum(), 1)

        turnover = float(np.abs(new_w - weights).sum()) / 2.0
        tc       = TRANSACTION_COST * turnover
        port_ret = float(np.dot(new_w, ret_test.iloc[t].values)) - tc
        rets.append(port_ret)

        tracker.update(new_w, price_lvl.iloc[t].values)
        weights = new_w.copy()

    return pd.Series(rets, index=ret_test.index, name=mode)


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
        if active_mask is not None and date in active_mask.index:
            mask_t = active_mask.loc[date].values.astype(bool)
        else:
            mask_t = np.ones(n_assets, dtype=bool)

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
        if total > 1e-8:
            baseline_w /= total
        else:
            baseline_w = mask_t.astype(float) / max(mask_t.sum(), 1)

        forecast = float(forecasts.get(date, 0.0))
        new_w, _ = strategy.apply(baseline_w, ur, forecast, active_mask=mask_t)

        new_w = np.clip(new_w, 0.0, None)
        if new_w.sum() < 1e-8:
            new_w = mask_t.astype(float) / max(mask_t.sum(), 1)

        turnover = float(np.abs(new_w - weights).sum()) / 2.0
        tc       = TRANSACTION_COST * turnover
        port_ret = float(np.dot(new_w, ret_test.iloc[t].values)) - tc
        rets.append(port_ret)

        tracker.update(new_w, price_lvl.iloc[t].values)
        weights = new_w.copy()

    return pd.Series(rets, index=ret_test.index, name="bbapt")


def _mv_dynamic_backtest(returns: pd.DataFrame, active_mask: Optional[pd.DataFrame],
                         estimation_window: int = 60,
                         tc: float = TRANSACTION_COST) -> pd.Series:
    """Rolling Markowitz with per-date active-asset filtering."""
    N        = len(returns.columns)
    T        = len(returns)
    tickers  = returns.columns.tolist()
    prev_w   = np.zeros(N)
    rets_out = []

    for t in range(T):
        date = returns.index[t]
        if active_mask is not None and date in active_mask.index:
            mask_t = active_mask.loc[date].values.astype(bool)
        else:
            mask_t = np.ones(N, dtype=bool)

        active_tickers = [tickers[i] for i in range(N) if mask_t[i]]
        n_active = len(active_tickers)

        if t >= estimation_window and n_active >= 5:
            window       = returns[active_tickers].iloc[t - estimation_window:t]
            valid_cols   = window.columns[window.notna().all(axis=0)]
            window_valid = window[valid_cols].dropna()
            if len(valid_cols) >= 5:
                wdict = markowitz_weights(window_valid)
            else:
                wdict = {tkr: 1.0 / max(len(active_tickers), 1)
                         for tkr in active_tickers}
        else:
            wdict = {tkr: 1.0 / max(n_active, 1) for tkr in active_tickers}

        new_w = np.array([wdict.get(tkr, 0.0) for tkr in tickers], dtype=float)
        total = new_w.sum()
        new_w = new_w / total if total > 0 else mask_t.astype(float) / max(mask_t.sum(), 1)

        asset_rets = returns.iloc[t].values.astype(float)
        np.nan_to_num(asset_rets, nan=0.0, copy=False)
        gross_ret = float(np.dot(new_w, asset_rets))
        turnover  = float(np.abs(new_w - prev_w).sum())
        net_ret   = gross_ret - tc * turnover
        rets_out.append(net_ret)
        prev_w = new_w.copy()

    return pd.Series(rets_out, index=returns.index, name="markowitz_return")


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
# Run one study period
# ---------------------------------------------------------------------------

def _run_period(ohlcv: pd.DataFrame, tickers: list, period_cfg: dict,
                full_mode: bool) -> dict:
    close   = ohlcv["close"][tickers].replace(0, float("nan")).ffill().dropna(how="all")
    # Use fillna(0) instead of dropna(): late-entrant tickers (e.g. DOW added
    # Apr-2019) would be NaN until their first day, causing dropna(how='any')
    # to eliminate all pre-2019 rows.  The dynamic active-mask zeroes them out.
    returns = close.pct_change().iloc[1:].fillna(0.0)

    indicators = compute_indicators(ohlcv, tickers)
    indicators = indicators.reindex(returns.index).fillna(0.0)

    # Dynamic mask on the full date range
    full_mask = build_dynamic_universe_mask(returns.index)
    # Align mask columns to tickers
    mask_cols = [t for t in tickers if t in full_mask.columns]
    full_mask = full_mask.reindex(columns=tickers, fill_value=False)

    train_mask  = returns.index <= period_cfg["train_end"]
    test_mask   = returns.index >= period_cfg["test_start"]
    # Apply period data boundaries
    data_start  = pd.Timestamp(period_cfg["data_start"])
    data_end    = pd.Timestamp(period_cfg["data_end"])
    train_mask &= (returns.index >= data_start)
    test_mask  &= (returns.index <= data_end)

    ret_train = returns[train_mask]
    ret_test  = returns[test_mask]
    ind_train = indicators[train_mask]
    ind_test  = indicators[test_mask]

    mask_train = full_mask[train_mask]
    mask_test  = full_mask[test_mask]

    if len(ret_train) < 10 or len(ret_test) < 5:
        print("  ✗ Insufficient data for this period")
        return {}

    if len(ind_train) > 1:
        ind_train, ind_test = standardize_features(ind_train, ind_test)

    n_assets = len(tickers)
    print(f"  Train: {len(ret_train)} d  Test: {len(ret_test)} d  Assets: {n_assets}")

    # Agent
    if full_mode:
        print("  Training A2C…", end=" ", flush=True)
        try:
            agent = _train_a2c(ret_train, ind_train, mask_train, n_epochs=30)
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

    # MV (prepend 60 rows of train data for warm-up)
    mv_input = pd.concat([ret_train.iloc[-60:], ret_test])
    mv_mask  = pd.concat([mask_train.iloc[-60:], mask_test])
    try:
        mv_s = _mv_dynamic_backtest(mv_input, mv_mask, estimation_window=60)
        mv_s = mv_s[mv_s.index >= period_cfg["test_start"]]
    except Exception as exc:
        print(f"  MV fallback EW ({exc})")
        mv_s = ew_s
    metrics["MV"] = compute_metrics(mv_s, ANN_FACTOR)

    # RL-N / LA / OC
    for label, mode in [("RL-N", "neutral"), ("LA", "loss_aversion"), ("OC", "overconfidence")]:
        try:
            s = _rl_backtest(agent, mode, ret_test, ind_test, active_mask=mask_test)
        except Exception as exc:
            print(f"  {label} fallback EW ({exc})")
            s = ew_s.rename(label)
        metrics[label] = compute_metrics(s, ANN_FACTOR)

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

def run_experiment_3(full_mode: bool = False) -> dict:
    print("=" * 60)
    print("EXP 3: DJIA Dynamic-Universe Behavioral RL")
    print(f"Mode : {'FULL' if full_mode else 'FAST'}")
    print("=" * 60)

    print("\nLoading DJIA data…")
    ohlcv   = load_djia_data()
    tickers = sorted(set(ohlcv["close"].columns.tolist()) & set(_ALL_EVER_TICKERS))
    print(f"  All-ever tickers in data: {len(tickers)}")

    all_results: dict = {}

    for period_name, period_cfg in STUDY_PERIODS.items():
        print(f"\n{'─' * 50}")
        print(f"Period: {period_name}")

        metrics = _run_period(ohlcv, tickers, period_cfg, full_mode)
        all_results[period_name] = metrics

        # Print Sharpe comparison
        paper_targets = period_cfg["paper_targets"]
        print(f"\n  {'Strategy':<10} {'Sharpe':>8} {'Paper':>8}")
        print(f"  {'─'*10} {'─'*8} {'─'*8}")
        for strat in ("EW", "MV", "RL-N", "LA", "OC", "BBAPT"):
            comp  = metrics.get(strat, {}).get("Sharpe", float("nan"))
            paper = paper_targets.get(strat, float("nan"))
            print(f"  {strat:<10} {comp:>8.3f} {paper:>8.3f}")

    _save_results(all_results)
    return all_results


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def _save_results(all_results: dict) -> None:
    with open(RESULTS_DIR / "exp3_metrics.json", "w") as fh:
        json.dump(all_results, fh, indent=2, default=str)

    n_periods = len(all_results)
    if n_periods == 0:
        return

    fig, axes = plt.subplots(1, n_periods, figsize=(7 * n_periods, 5))
    if n_periods == 1:
        axes = [axes]

    strategies = ["EW", "MV", "RL-N", "LA", "OC", "BBAPT"]
    for ax, (period_name, metrics) in zip(axes, all_results.items()):
        sharpes = [metrics.get(s, {}).get("Sharpe", 0.0) for s in strategies]
        ax.bar(strategies, sharpes)
        ax.set_title(period_name.replace("_", " ").title())
        ax.set_ylabel("Sharpe Ratio")
        ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Exp 3: DJIA Dynamic-Universe Behavioral RL", fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_sharpe_bars.png", dpi=100, bbox_inches="tight")
    plt.close()

    print(f"\nResults saved → {RESULTS_DIR}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 3: DJIA Dynamic-Universe Behavioral RL")
    parser.add_argument("--full", action="store_true",
                        help="Run actual A2C training instead of the fast proxy")
    args = parser.parse_args()
    run_experiment_3(full_mode=args.full)
