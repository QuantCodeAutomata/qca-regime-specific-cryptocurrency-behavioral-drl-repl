"""
Exp 1: Regime-Specific Cryptocurrency Behavioral DRL

Reproduces the regime-level cryptocurrency experiments comparing:
- Neutral RL portfolio agent
- Loss-aversion behavioral overlay
- Overconfidence behavioral overlay
Across 4 paper-defined regimes using A2C, A3C, DDPG backbones.

Paper-reported FCR targets (A2C):
  LA:      low=1.313, trending=1.328, high=0.843, total=1.552
  OC:      low=1.105, trending=2.176, high=0.715, total=1.130
  Neutral: low=1.107, trending=1.728, high=0.659, total=1.571

TWO-MODE OPERATION
------------------
FAST (default): EqualWeightAgent proxy; no RL training; validates
    the behavioral overlay pipeline end-to-end in <2 min.
FULL (--full):  Actual A2C / A3C / DDPG training (n_epochs=30).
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

from data.download_crypto import load_crypto_data
from src.behavioral import LossAversionOverlay, OverconfidenceOverlay
from src.environment import PortfolioEnv
from src.features import UnrealizedReturnTracker, compute_indicators, standardize_features
from src.metrics import compute_cumulative_wealth, compute_metrics, save_metrics_to_markdown
from src.models import A2CAgent, A3CAgent, DDPGAgent

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent.parent / "config" / "regimes.yaml"
with open(CONFIG_PATH) as _f:
    CONFIG = yaml.safe_load(_f)

REGIMES = CONFIG["regimes"]
BEHAVIORAL_PARAMS = CONFIG["behavioral_params"]
EXPECTED_FCR = CONFIG["expected_fcr"]

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TRANSACTION_COST = 0.001
ANN_FACTOR = 252
DEVICE = "cpu"


# ---------------------------------------------------------------------------
# Agent helpers
# ---------------------------------------------------------------------------

class _EqualWeightAgent:
    """Equal-weight proxy used in FAST mode (no RL training)."""

    def __init__(self, n_assets: int) -> None:
        self.n_assets = n_assets

    def get_weights(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        return np.ones(self.n_assets) / self.n_assets


def _train_rl_agent(agent_cls, ret_train: pd.DataFrame, ind_train: pd.DataFrame,
                    n_assets: int, n_epochs: int = 30):
    """Train *agent_cls* on the given training data and return the fitted agent."""
    n_features = ind_train.shape[1] if ind_train is not None and len(ind_train.columns) > 0 else 0
    input_dim = n_assets * (n_features // n_assets if n_assets > 0 else 0) + n_assets

    agent = agent_cls(input_dim=max(input_dim, n_assets), n_assets=n_assets, device=DEVICE)

    feat = ind_train if (ind_train is not None and len(ind_train.columns) > 0) else pd.DataFrame(
        index=ret_train.index
    )
    env = PortfolioEnv(
        returns=ret_train,
        features=feat,
        n_assets=n_assets,
        transaction_cost=TRANSACTION_COST,
    )
    agent.train_on_env(env, n_epochs=n_epochs)
    return agent


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _get_regime_data(ohlcv: pd.DataFrame, tickers: list, regime_name: str):
    """Return (ret_train, ret_test, ind_train_norm, ind_test_norm) for a regime."""
    regime = REGIMES[regime_name]

    # Replace zero prices with NaN then forward-fill (crypto data sometimes
    # records 0 for illiquid assets, which propagates as NaN in pct_change).
    close = ohlcv["close"][tickers].replace(0, float("nan")).ffill().dropna(how="all")
    returns = close.pct_change().iloc[1:].fillna(0.0)

    indicators = compute_indicators(ohlcv, tickers)
    indicators = indicators.reindex(returns.index).fillna(0.0)

    train_mask = (returns.index >= regime["train_start"]) & (returns.index <= regime["train_end"])
    test_mask  = (returns.index >= regime["test_start"])  & (returns.index <= regime["test_end"])

    ret_train = returns[train_mask]
    ret_test  = returns[test_mask]
    ind_train = indicators[train_mask]
    ind_test  = indicators[test_mask]

    if len(ind_train) > 1:
        ind_train_norm, ind_test_norm = standardize_features(ind_train, ind_test)
    else:
        ind_train_norm, ind_test_norm = ind_train, ind_test

    return ret_train, ret_test, ind_train_norm, ind_test_norm


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def _backtest(agent, mode: str, ret_test: pd.DataFrame,
              ind_test: pd.DataFrame, regime_name: str) -> pd.Series:
    """Run one backtest leg; return daily net-return series."""
    n_assets = ret_test.shape[1]
    la_params = BEHAVIORAL_PARAMS["loss_aversion"].get(regime_name, {})
    oc_params = BEHAVIORAL_PARAMS["overconfidence"].get(regime_name, {})

    la_overlay = LossAversionOverlay(**la_params) if la_params else LossAversionOverlay()
    oc_overlay = OverconfidenceOverlay(**oc_params) if oc_params else OverconfidenceOverlay()

    tracker   = UnrealizedReturnTracker(n_assets)
    weights   = np.ones(n_assets) / n_assets
    price_lvl = (1.0 + ret_test).cumprod()

    has_features = ind_test is not None and len(ind_test.columns) > 0

    daily_returns = []
    for t in range(len(ret_test)):
        # Build observation
        if has_features:
            feat = ind_test.iloc[t].values
        else:
            feat = np.array([], dtype=float)

        ur  = tracker.get_unrealized_returns(price_lvl.iloc[t].values)
        obs = np.concatenate([feat, ur]).astype(np.float32)
        # Guard: replace any residual inf/nan before feeding to the network
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

        # RL baseline weights
        try:
            baseline_w = agent.get_weights(obs)
            if np.any(np.isnan(baseline_w)) or np.any(np.isinf(baseline_w)):
                baseline_w = np.ones(n_assets) / n_assets
        except Exception:
            baseline_w = np.ones(n_assets) / n_assets

        # Apply behavioral overlay
        if mode == "loss_aversion":
            new_w = la_overlay.apply(baseline_w, ur)
        elif mode == "overconfidence":
            new_w = oc_overlay.apply(baseline_w, ur)
        else:
            new_w = baseline_w

        new_w = np.clip(new_w, 0.0, None)
        total = new_w.sum()
        if total < 1e-8:
            new_w = np.ones(n_assets) / n_assets
        elif mode not in ("overconfidence",) and total > 0:
            # LA: sum ≤ eta_LA; neutral: sum = 1
            pass  # already correctly scaled by overlay

        # Transaction cost (half-turn)
        turnover = float(np.abs(new_w - weights).sum()) / 2.0
        tc = TRANSACTION_COST * turnover

        # Net portfolio return
        asset_rets = ret_test.iloc[t].values
        port_ret = float(np.dot(new_w[:n_assets], asset_rets)) - tc
        daily_returns.append(port_ret)

        tracker.update(new_w[:n_assets], price_lvl.iloc[t].values)
        weights = new_w[:n_assets]

    return pd.Series(daily_returns, index=ret_test.index, name=mode)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment_1(full_mode: bool = False) -> dict:
    """Run Experiment 1 and return the nested metrics dict."""
    print("=" * 60)
    print("EXP 1: Regime-Specific Cryptocurrency Behavioral DRL")
    mode_label = "FULL (n_epochs=30)" if full_mode else "FAST (equal-weight proxy)"
    print(f"Mode : {mode_label}")
    print("=" * 60)

    print("\nLoading crypto data…")
    ohlcv = load_crypto_data()
    available_tickers = ohlcv["close"].columns.tolist()
    print(f"Tickers ({len(available_tickers)}): {available_tickers}")

    agent_classes = {"A2C": A2CAgent, "A3C": A3CAgent, "DDPG": DDPGAgent}
    n_epochs = 30 if full_mode else 5

    all_metrics: dict    = {}
    all_cumulative: dict = {}

    for regime_name in REGIMES:
        print(f"\n{'─' * 50}")
        print(f"Regime: {regime_name}")

        try:
            ret_train, ret_test, ind_train, ind_test = _get_regime_data(
                ohlcv, available_tickers, regime_name
            )
        except Exception as exc:
            print(f"  ✗ Data error: {exc}")
            continue

        if len(ret_test) < 5:
            print(f"  ✗ Insufficient test data ({len(ret_test)} rows)")
            continue

        tickers  = ret_test.columns.tolist()
        n_assets = len(tickers)
        print(f"  Train: {len(ret_train)} days | Test: {len(ret_test)} days | Assets: {n_assets}")

        all_metrics[regime_name]    = {}
        all_cumulative[regime_name] = {}

        for agent_name, agent_cls in agent_classes.items():
            if full_mode:
                print(f"  Training {agent_name} (n_epochs={n_epochs})…", end=" ", flush=True)
                try:
                    agent = _train_rl_agent(agent_cls, ret_train, ind_train,
                                            n_assets, n_epochs=n_epochs)
                    print("done")
                except Exception as exc:
                    print(f"failed ({exc}), using equal-weight proxy")
                    agent = _EqualWeightAgent(n_assets)
            else:
                agent = _EqualWeightAgent(n_assets)

            mode_metrics: dict = {}
            for mode in ("neutral", "loss_aversion", "overconfidence"):
                try:
                    series  = _backtest(agent, mode, ret_test, ind_test, regime_name)
                    metrics = compute_metrics(series, ann_factor=ANN_FACTOR)
                    mode_metrics[mode] = metrics

                    key = f"{agent_name}_{mode}"
                    all_cumulative[regime_name][key] = compute_cumulative_wealth(series)

                    print(f"    {agent_name}/{mode:20s} FCR={metrics['FCR']:+.3f}  "
                          f"Sharpe={metrics['Sharpe']:+.3f}")
                except Exception as exc:
                    print(f"    {agent_name}/{mode}: error — {exc}")

            all_metrics[regime_name][agent_name] = mode_metrics

    _save_results(all_metrics, all_cumulative)
    _print_paper_comparison(all_metrics)
    return all_metrics


# ---------------------------------------------------------------------------
# Saving / reporting
# ---------------------------------------------------------------------------

def _save_results(all_metrics: dict, all_cumulative: dict) -> None:
    """Persist metrics JSON, markdown table, and cumulative-wealth plot."""
    # JSON
    with open(RESULTS_DIR / "exp1_metrics.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2, default=str)

    # Cumulative-wealth plot (A2C only for clarity)
    regime_list = list(REGIMES.keys())
    n_rows = (len(regime_list) + 1) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 5 * n_rows))
    axes = np.array(axes).flatten()

    for idx, regime_name in enumerate(regime_list):
        ax = axes[idx]
        if regime_name not in all_cumulative:
            ax.set_title(f"{regime_name}\n(no data)")
            ax.axis("off")
            continue
        for key, series in all_cumulative[regime_name].items():
            if "A2C" in key:
                label = key.replace("A2C_", "")
                ax.plot(series.values, label=label)
        ax.set_title(regime_name.replace("_", " ").title())
        ax.set_xlabel("Trading Days")
        ax.set_ylabel("Cumulative Wealth")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for idx in range(len(regime_list), len(axes)):
        axes[idx].axis("off")

    plt.suptitle("Exp 1: Regime-Specific Crypto Behavioral DRL (A2C)", fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_cumulative_wealth.png", dpi=100, bbox_inches="tight")
    plt.close()

    # Markdown
    lines = ["# Experiment 1: Regime-Specific Cryptocurrency Behavioral DRL\n",
             "## Paper FCR targets (A2C)\n",
             "| Regime | LA (paper) | OC (paper) | Neutral (paper) |",
             "|--------|-----------|-----------|----------------|"]
    for r in REGIMES:
        la = EXPECTED_FCR.get("loss_aversion", {}).get(r, "—")
        oc = EXPECTED_FCR.get("overconfidence", {}).get(r, "—")
        ne = EXPECTED_FCR.get("neutral", {}).get(r, "—")
        lines.append(f"| {r} | {la} | {oc} | {ne} |")

    lines += ["\n## Computed Results\n"]
    for regime_name, regime_data in all_metrics.items():
        lines.append(f"### {regime_name}\n")
        lines.append("| Agent | Mode | FCR | AR | Sharpe | Vol | MDD |")
        lines.append("|-------|------|-----|----|--------|-----|-----|")
        for agent_name, mode_data in regime_data.items():
            for mode, m in mode_data.items():
                lines.append(
                    f"| {agent_name} | {mode} "
                    f"| {m.get('FCR', float('nan')):.3f} "
                    f"| {m.get('AR', float('nan')):.3f} "
                    f"| {m.get('Sharpe', float('nan')):.3f} "
                    f"| {m.get('Vol', float('nan')):.3f} "
                    f"| {m.get('MDD', float('nan')):.3f} |"
                )
        lines.append("")

    with open(RESULTS_DIR / "exp1_results.md", "w") as fh:
        fh.write("\n".join(lines))

    print(f"\nResults saved → {RESULTS_DIR}")


def _print_paper_comparison(all_metrics: dict) -> None:
    """Print computed vs paper FCR for A2C, all regimes."""
    print("\n" + "=" * 60)
    print("Computed FCR vs Paper Targets (A2C)")
    print("=" * 60)
    header = f"{'Regime':<28} {'Mode':<14} {'Computed':>10} {'Paper':>10}"
    print(header)
    print("-" * len(header))
    for regime_name, regime_data in all_metrics.items():
        a2c_data = regime_data.get("A2C", {})
        for mode in ("neutral", "loss_aversion", "overconfidence"):
            computed = a2c_data.get(mode, {}).get("FCR", float("nan"))
            paper    = EXPECTED_FCR.get(mode, {}).get(regime_name, float("nan"))
            print(f"{regime_name:<28} {mode:<14} {computed:>10.3f} {paper:>10.3f}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 1: Regime-Specific Crypto Behavioral DRL")
    parser.add_argument("--full", action="store_true",
                        help="Run actual RL training (n_epochs=30) instead of the fast proxy")
    args = parser.parse_args()
    run_experiment_1(full_mode=args.full)
