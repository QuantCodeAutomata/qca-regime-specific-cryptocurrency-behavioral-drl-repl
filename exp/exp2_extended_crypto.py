"""
Exp 2: Extended Cryptocurrency Benchmark (2018-01-01 → 2024-06-30)

Compares six portfolio strategies on a long-horizon crypto dataset:
  EW      – Equal-weight buy-and-hold
  MV      – Rolling Markowitz (max-Sharpe, 60-day window)
  RL-N    – Neutral A2C agent
  LA      – A2C + Loss-Aversion overlay
  OC      – A2C + Overconfidence overlay
  BBAPT   – A2C + mode-switching (TimesNet/OLS forecast → LA/OC/Neutral)

Paper targets:
  EW    FCR=1.86  AR=16.4%  Sharpe=0.72
  MV    FCR=2.41  AR=18.9%  Sharpe=0.88
  RL-N  FCR=3.12             Sharpe=1.14
  LA    FCR=2.74             Sharpe=1.21
  OC    FCR=3.98             Sharpe=1.03
  BBAPT FCR=4.22             Sharpe=1.28

TWO-MODE OPERATION
------------------
FAST (default): EqualWeightAgent proxy; LinearForecaster; <3 min total.
FULL (--full):  A2C training (n_epochs=30); LinearForecaster (TimesNet too slow
                for a CI run; use --full on a machine with adequate time).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.download_crypto import CRYPTO_TICKERS, generate_synthetic_crypto_data, load_crypto_data
from src.bbapt import BBAPTStrategy, compute_market_return
from src.behavioral import LossAversionOverlay, OverconfidenceOverlay
from src.environment import PortfolioEnv
from src.features import UnrealizedReturnTracker, compute_indicators, standardize_features
from src.markowitz import equal_weight_backtest, markowitz_backtest
from src.metrics import compute_cumulative_wealth, compute_metrics, save_metrics_to_markdown
from src.models import A2CAgent
from src.timesnet import LinearForecaster, MarketForecaster

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent.parent / "config" / "regimes.yaml"
with open(CONFIG_PATH) as _f:
    CONFIG = yaml.safe_load(_f)

BEHAVIORAL_PARAMS = CONFIG["behavioral_params"]

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TRANSACTION_COST = 0.001
ANN_FACTOR = 252
DEVICE = "cpu"

# Full study period
# Note: cache starts at 2019-01-01; we align to the paper's total-period
# train/test split (exp1) so that synthetic fallback is never triggered.
DATA_START   = "2019-01-01"
DATA_END     = "2024-06-30"
TRAIN_END    = "2022-06-07"   # paper total-period train end
TEST_START   = "2022-06-08"   # paper total-period test start

# Use total_period behavioral params for the extended study
LA_PARAMS = BEHAVIORAL_PARAMS["loss_aversion"]["total_period"]
OC_PARAMS = BEHAVIORAL_PARAMS["overconfidence"]["total_period"]

PAPER_TARGETS = {
    "EW":    {"FCR": 1.86, "AR": 0.164, "Sharpe": 0.72},
    "MV":    {"FCR": 2.41, "AR": 0.189, "Sharpe": 0.88},
    "RL-N":  {"FCR": 3.12, "AR": None,  "Sharpe": 1.14},
    "LA":    {"FCR": 2.74, "AR": None,  "Sharpe": 1.21},
    "OC":    {"FCR": 3.98, "AR": None,  "Sharpe": 1.03},
    "BBAPT": {"FCR": 4.22, "AR": None,  "Sharpe": 1.28},
}


# ---------------------------------------------------------------------------
# Agent helpers
# ---------------------------------------------------------------------------

class _EqualWeightAgent:
    def __init__(self, n_assets: int) -> None:
        self.n_assets = n_assets

    def get_weights(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        return np.ones(self.n_assets) / self.n_assets


def _train_a2c(ret_train: pd.DataFrame, ind_train: pd.DataFrame, n_epochs: int = 30):
    n_assets   = ret_train.shape[1]
    n_features = ind_train.shape[1] if len(ind_train.columns) > 0 else 0
    input_dim  = n_assets * (n_features // max(n_assets, 1)) + n_assets
    agent = A2CAgent(input_dim=max(input_dim, n_assets), n_assets=n_assets, device=DEVICE)
    feat  = ind_train if len(ind_train.columns) > 0 else pd.DataFrame(index=ret_train.index)
    env   = PortfolioEnv(returns=ret_train, features=feat,
                         n_assets=n_assets, transaction_cost=TRANSACTION_COST)
    agent.train_on_env(env, n_epochs=n_epochs)
    return agent


# ---------------------------------------------------------------------------
# Backtest helpers
# ---------------------------------------------------------------------------

def _rl_backtest(agent, mode: str, ret_test: pd.DataFrame,
                 ind_test: pd.DataFrame) -> pd.Series:
    """Neutral / LA / OC backtest using get_weights + overlay."""
    n_assets  = ret_test.shape[1]
    la_overlay = LossAversionOverlay(**LA_PARAMS)
    oc_overlay = OverconfidenceOverlay(**OC_PARAMS)

    tracker   = UnrealizedReturnTracker(n_assets)
    weights   = np.ones(n_assets) / n_assets
    price_lvl = (1.0 + ret_test).cumprod()
    has_feat  = len(ind_test.columns) > 0

    rets = []
    for t in range(len(ret_test)):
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

        if mode == "loss_aversion":
            new_w = la_overlay.apply(baseline_w, ur)
        elif mode == "overconfidence":
            new_w = oc_overlay.apply(baseline_w, ur)
        else:
            new_w = baseline_w

        new_w = np.clip(new_w, 0.0, None)
        if new_w.sum() < 1e-8:
            new_w = np.ones(n_assets) / n_assets

        turnover = float(np.abs(new_w - weights).sum()) / 2.0
        tc       = TRANSACTION_COST * turnover
        port_ret = float(np.dot(new_w[:n_assets], ret_test.iloc[t].values)) - tc
        rets.append(port_ret)

        tracker.update(new_w[:n_assets], price_lvl.iloc[t].values)
        weights = new_w[:n_assets]

    return pd.Series(rets, index=ret_test.index, name=mode)


def _bbapt_backtest(agent, ret_test: pd.DataFrame, ind_test: pd.DataFrame,
                    forecasts: pd.Series) -> pd.Series:
    """BBAPT mode-switching backtest using BBAPTStrategy."""
    n_assets  = ret_test.shape[1]
    strategy  = BBAPTStrategy(la_params=LA_PARAMS, oc_params=OC_PARAMS, threshold=0.015)
    tracker   = UnrealizedReturnTracker(n_assets)
    weights   = np.ones(n_assets) / n_assets
    price_lvl = (1.0 + ret_test).cumprod()
    has_feat  = len(ind_test.columns) > 0

    rets = []
    for t, date in enumerate(ret_test.index):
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

        forecast = float(forecasts.get(date, 0.0))
        new_w, _ = strategy.apply(baseline_w, ur, forecast)

        new_w = np.clip(new_w, 0.0, None)
        if new_w.sum() < 1e-8:
            new_w = np.ones(n_assets) / n_assets

        turnover = float(np.abs(new_w - weights).sum()) / 2.0
        tc       = TRANSACTION_COST * turnover
        port_ret = float(np.dot(new_w[:n_assets], ret_test.iloc[t].values)) - tc
        rets.append(port_ret)

        tracker.update(new_w[:n_assets], price_lvl.iloc[t].values)
        weights = new_w[:n_assets]

    return pd.Series(rets, index=ret_test.index, name="bbapt")


def _build_forecasts(ret_train: pd.DataFrame, ret_test: pd.DataFrame,
                     full_mode: bool) -> pd.Series:
    """Generate one-step-ahead market-return forecasts for the test period."""
    market_train = compute_market_return(ret_train)
    market_test  = compute_market_return(ret_test)
    combined     = pd.concat([market_train, market_test])
    start_idx    = len(market_train)

    if full_mode:
        forecaster = MarketForecaster(seq_len=30, device=DEVICE)
    else:
        forecaster = LinearForecaster(seq_len=20)

    forecaster.fit(market_train)
    raw = forecaster.predict_rolling(combined, start_idx=start_idx)

    # Align to test index (first day gets 0.0 if no forecast available)
    aligned = pd.Series(0.0, index=ret_test.index)
    for d in raw.index:
        if d in aligned.index:
            aligned[d] = float(raw[d])
    return aligned


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment_2(full_mode: bool = False) -> dict:
    print("=" * 60)
    print("EXP 2: Extended Cryptocurrency Benchmark (2018-2024)")
    mode_label = "FULL (A2C n_epochs=30)" if full_mode else "FAST (equal-weight proxy)"
    print(f"Mode : {mode_label}")
    print("=" * 60)

    # --- Data ---
    print("\nLoading/generating crypto data…")
    try:
        ohlcv = load_crypto_data()
        if ohlcv.index[0] > pd.Timestamp("2019-06-01"):
            raise ValueError("Cache too short")
    except Exception:
        ohlcv = generate_synthetic_crypto_data(
            start=DATA_START, end=DATA_END, tickers=CRYPTO_TICKERS[:10]
        )
    tickers = ohlcv["close"].columns.tolist()
    print(f"  Date range: {ohlcv.index[0].date()} → {ohlcv.index[-1].date()}")
    print(f"  Tickers   : {tickers}")

    # --- Returns & features ---
    # Replace zero prices with NaN then forward-fill (crypto data sometimes
    # records 0 for illiquid assets, which propagates as NaN in pct_change).
    close   = ohlcv["close"][tickers].replace(0, float("nan")).ffill().dropna(how="all")
    returns = close.pct_change().iloc[1:].fillna(0.0)

    indicators = compute_indicators(ohlcv, tickers)
    indicators = indicators.reindex(returns.index).fillna(0.0)

    train_mask = returns.index <= TRAIN_END
    test_mask  = returns.index >= TEST_START

    ret_train  = returns[train_mask]
    ret_test   = returns[test_mask]
    ind_train  = indicators[train_mask]
    ind_test   = indicators[test_mask]

    if len(ind_train) > 1:
        ind_train, ind_test = standardize_features(ind_train, ind_test)

    n_assets = len(tickers)
    print(f"  Train: {len(ret_train)} days | Test: {len(ret_test)} days | Assets: {n_assets}")

    # --- Markowitz needs warm-up: prepend 60 rows of train data ---
    mv_input = pd.concat([ret_train.iloc[-60:], ret_test])

    # --- Strategies ---
    all_metrics: dict = {}
    all_series:  dict = {}

    # 1. EW
    print("\n[1/6] Equal-weight…")
    ew_series = equal_weight_backtest(ret_test, transaction_cost=TRANSACTION_COST)
    all_metrics["EW"]   = compute_metrics(ew_series, ANN_FACTOR)
    all_series["EW"]    = compute_cumulative_wealth(ew_series)
    _print_row("EW", all_metrics["EW"])

    # 2. MV
    print("[2/6] Markowitz…")
    try:
        mv_full = markowitz_backtest(mv_input, estimation_window=60,
                                     transaction_cost=TRANSACTION_COST)
        mv_series = mv_full[mv_full.index >= TEST_START]
    except Exception as exc:
        print(f"  MV failed ({exc}), falling back to EW")
        mv_series = ew_series
    all_metrics["MV"]  = compute_metrics(mv_series, ANN_FACTOR)
    all_series["MV"]   = compute_cumulative_wealth(mv_series)
    _print_row("MV", all_metrics["MV"])

    # 3. RL-N / LA / OC
    print("[3/6] Training A2C + applying behavioral overlays…")
    if full_mode:
        print("  Training A2C (n_epochs=30)…", end=" ", flush=True)
        try:
            agent = _train_a2c(ret_train, ind_train, n_epochs=30)
            print("done")
        except Exception as exc:
            print(f"failed ({exc})")
            agent = _EqualWeightAgent(n_assets)
    else:
        agent = _EqualWeightAgent(n_assets)

    for label, mode in [("RL-N", "neutral"), ("LA", "loss_aversion"), ("OC", "overconfidence")]:
        try:
            s = _rl_backtest(agent, mode, ret_test, ind_test)
        except Exception as exc:
            print(f"  {label} failed ({exc}), using EW")
            s = ew_series.rename(label)
        all_metrics[label] = compute_metrics(s, ANN_FACTOR)
        all_series[label]  = compute_cumulative_wealth(s)
        _print_row(label, all_metrics[label])

    # 4. BBAPT
    print("[6/6] BBAPT (forecast + mode-switching)…")
    try:
        forecasts = _build_forecasts(ret_train, ret_test, full_mode)
        bbapt_s   = _bbapt_backtest(agent, ret_test, ind_test, forecasts)
    except Exception as exc:
        print(f"  BBAPT failed ({exc}), using RL-N")
        bbapt_s = all_series.get("RL-N", compute_cumulative_wealth(ew_series))
    all_metrics["BBAPT"] = compute_metrics(bbapt_s if isinstance(bbapt_s, pd.Series) and
                                            not isinstance(bbapt_s.index, pd.RangeIndex)
                                            else bbapt_s, ANN_FACTOR)
    all_series["BBAPT"] = compute_cumulative_wealth(bbapt_s if isinstance(bbapt_s, pd.Series)
                                                     else ew_series)
    _print_row("BBAPT", all_metrics["BBAPT"])

    _save_results(all_metrics, all_series)
    _print_paper_comparison(all_metrics)
    return all_metrics


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def _print_row(label: str, m: dict) -> None:
    print(f"  {label:<8} FCR={m.get('FCR', float('nan')):+.3f}  "
          f"AR={m.get('AR', float('nan')):+.3f}  "
          f"Sharpe={m.get('Sharpe', float('nan')):+.3f}")


def _save_results(all_metrics: dict, all_series: dict) -> None:
    with open(RESULTS_DIR / "exp2_metrics.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2, default=str)

    # Cumulative wealth plot
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, series in all_series.items():
        ax.plot(series.values, label=label)
    ax.set_title("Exp 2: Extended Crypto Benchmark – Cumulative Wealth")
    ax.set_xlabel("Trading Days (Test Period)")
    ax.set_ylabel("Cumulative Wealth")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_cumulative.png", dpi=100, bbox_inches="tight")
    plt.close()

    # Risk-return scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, m in all_metrics.items():
        vol    = m.get("Vol", float("nan"))
        sharpe = m.get("Sharpe", float("nan"))
        if not (np.isnan(vol) or np.isnan(sharpe)):
            ax.scatter(vol, sharpe, s=120, zorder=3)
            ax.annotate(label, (vol, sharpe), textcoords="offset points",
                        xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Annualised Volatility")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Exp 2: Risk-Return Scatter")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_risk_return.png", dpi=100, bbox_inches="tight")
    plt.close()

    # Markdown comparison
    strategies = list(all_metrics.keys())
    save_metrics_to_markdown(
        all_metrics,
        str(RESULTS_DIR / "exp2_results.md"),
        title="Exp 2: Extended Crypto Benchmark",
    )
    print(f"\nResults saved → {RESULTS_DIR}")


def _print_paper_comparison(all_metrics: dict) -> None:
    print("\n" + "=" * 60)
    print("Computed vs Paper Targets")
    print("=" * 60)
    hdr = f"{'Strategy':<10} {'FCR (comp)':>12} {'FCR (paper)':>12} "
    hdr += f"{'Sharpe (comp)':>14} {'Sharpe (paper)':>15}"
    print(hdr)
    print("-" * len(hdr))
    for label, m in all_metrics.items():
        pt = PAPER_TARGETS.get(label, {})
        print(f"{label:<10} "
              f"{m.get('FCR', float('nan')):>12.3f} "
              f"{pt.get('FCR', float('nan')):>12.3f} "
              f"{m.get('Sharpe', float('nan')):>14.3f} "
              f"{pt.get('Sharpe', float('nan')):>15.3f}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 2: Extended Cryptocurrency Benchmark")
    parser.add_argument("--full", action="store_true",
                        help="Run actual A2C training instead of the fast proxy")
    args = parser.parse_args()
    run_experiment_2(full_mode=args.full)
