# Regime-Specific Cryptocurrency Behavioral DRL — Agent Notes

## Project Overview
Deep Reinforcement Learning project for cryptocurrency portfolio management
with regime-specific behavioral biases (loss aversion, overconfidence).

## Directory Layout
```
/workspace/project/
├── config/regimes.yaml        # Regime windows, tickers, behavioral params, expected FCR
├── data/
│   ├── __init__.py
│   ├── download_crypto.py     # Crypto OHLCV downloader (20 tickers, yfinance)
│   └── download_djia.py       # DJIA constituent history + downloader
├── src/
│   ├── __init__.py
│   ├── features.py            # Technical indicators (ta library) + UR tracker
│   ├── metrics.py             # Portfolio performance metrics (quantstats)
│   ├── behavioral.py          # Behavioral bias reward shaping
│   ├── environment.py         # RL portfolio environment
│   ├── markowitz.py           # Markowitz baseline
│   ├── bbapt.py               # BBAPT model
│   ├── timesnet.py            # TimesNet model
│   └── models/                # Neural network model files
├── exp/                       # Experiment scripts
├── results/                   # Output artifacts
└── tests/                     # Test suite
```

## Key Libraries
- **yfinance 1.5.2** — `yf.download(ticker, start, end, auto_adjust=True, progress=False)`
  - With `multi_level_index=True` (default), single-ticker downloads return MultiIndex
    columns `(field, ticker)`. Use `df.xs(ticker, axis=1, level=1)` to flatten.
- **ta 0.11.0** — Technical indicator library. Key classes:
  - `ta.momentum.RSIIndicator(close, window=14).rsi()`
  - `ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)` → `.macd()/.macd_signal()/.macd_diff()`
  - `ta.momentum.StochasticOscillator(high, low, close, window=14, smooth_window=3)` → `.stoch()/.stoch_signal()`
  - `ta.trend.CCIIndicator(high, low, close, window=20).cci()`
  - `ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()`
  - `ta.trend.ADXIndicator(high, low, close, window=14).adx()`
  - `ta.volatility.BollingerBands(close, window=20, window_dev=2)` → `.bollinger_pband()` for bb_pct
- **quantstats 0.0.81** — `qs.stats.max_drawdown(price_series)` (takes prices, not returns)

## Data Conventions
- MultiIndex OHLCV columns: `(field, ticker)` where field ∈ `['open','high','low','close','volume']` (lowercase)
- MultiIndex feature columns: `(indicator_name, ticker)`
- Date alignment strategy (crypto): **intersection** of dates across all valid tickers,
  with forward-fill up to 5 days before intersection.
- Minimum observations to include a ticker: 30.

## Regime Windows (from config/regimes.yaml)
| Regime                  | Train Start  | Train End    | Test Start   | Test End     |
|-------------------------|-------------|-------------|-------------|-------------|
| low_width_range_bound   | 2019-02-06  | 2019-12-22  | 2019-12-23  | 2020-03-12  |
| trending                | 2020-03-13  | 2020-11-08  | 2020-11-09  | 2021-01-08  |
| high_width_range_bound  | 2021-01-09  | 2022-02-23  | 2022-02-24  | 2022-06-07  |
| total_period            | 2019-02-06  | 2022-06-07  | 2022-06-08  | 2023-01-03  |

## Crypto Tickers (20)
`BTC-USD, ETH-USD, LTC-USD, LINK-USD, BCH-USD, UNI3-USD, XLM-USD, FIL-USD, BNB-USD,
SOL-USD, XRP-USD, ADA-USD, SHIB-USD, DOGE-USD, AVAX-USD, TRX-USD, DOT-USD, MATIC-USD,
ETC-USD, TON11419-USD`

## DJIA Universe Notes
- `DJIA_TICKERS_DEC_2019`: 30 tickers as of December 2019 (fixed/biased set)
- `get_djia_universe(date)`: returns dynamic constituent list for any date 2008-2024
- `build_dynamic_universe_mask(dates)`: boolean DataFrame of membership
- RTX is used in place of UTX (United Technologies became Raytheon Technologies in 2020;
  Yahoo Finance serves the full pre-merger history under RTX)
- All ever-tickers (2008-2024): 44 unique tickers

## Feature Engineering (14 indicators)
`rsi, macd, macd_signal, macd_hist, stoch_k, stoch_d, cci, atr, adx,
momentum, roc, bb_pct, ma_ratio, realized_vol`

Standardisation: z-score from **train only**, clipped to [-5, 5].

## Cache Files
- `data/cache/crypto_ohlcv.pkl` — crypto OHLCV MultiIndex DataFrame
- `data/cache/crypto_tickers.txt` — valid ticker list (one per line)
- `data/cache/djia_ohlcv.pkl` — DJIA OHLCV MultiIndex DataFrame

## Behavioral Overlays (src/behavioral.py)
Custom implementation (no library equivalent).

### LossAversionOverlay
- Multiplier: `m_i = 1+kappa_loss` if `ur_i <= theta_loss`; `1-kappa_gain` if `ur_i >= theta_gain`; `1` otherwise.
- Apply: `intermediate = baseline_weights * multipliers` → zero inactive → normalise → scale by `eta_LA`.
- Output sums to `eta_LA`; cash = `1 - eta_LA`.
- Defaults: `theta_loss=-0.06, theta_gain=0.04, kappa_loss=0.22, kappa_gain=0.18, eta_LA=0.78`.

### OverconfidenceOverlay
- Multiplier: `m_i = 1+lambda_up` if `ur_i >= theta_up`; `1+lambda_dd` if `ur_i <= theta_dd`; `1` otherwise.
- Same apply pipeline but scaled by `eta_OC > 1` → leveraged portfolio. Zero financing cost assumed.
- Defaults: `theta_up=0.06, theta_dd=-0.07, lambda_up=0.26, lambda_dd=0.20, eta_OC=1.18`.

### apply_behavioral_overlay
- `mode` in `{'neutral', 'loss_aversion', 'overconfidence'}`. Neutral returns baseline unchanged.
- Passes `la_params`/`oc_params` dicts as kwargs to the overlay constructors.

## TimesNet Forecaster (src/timesnet.py)
Custom PyTorch implementation (Wu et al., ICLR 2023).

### Architecture
- `Inception_Block_V1(in_ch, out_ch, num_kernels)`: parallel 2D convs with kernel sizes 1,3,5,...,2k+1; output is mean.
- `TimesBlock(seq_len, d_model, d_ff, top_k, num_kernels)`:
  - FFT on time axis → amplitudes → top-k dominant periods (excluding DC).
  - For each period p: pad → reshape to (B, d_model, ⌈T/p⌉, p) → Inception conv FFN → reshape back, truncate.
  - Amplitude-weighted softmax aggregation across periods.
  - Shared 2D FFN (Inception → GELU → Inception) across all periods.
- `TimesNet(seq_len, d_model, d_ff, n_layers, top_k, num_kernels, dropout)`:
  - Embedding: 1→d_model; n_layers TimesBlocks with residual + LayerNorm; head d_model→1 (last timestep).
- Input shape: `(B, seq_len, 1)`; Output: `(B, 1)`.

### MarketForecaster
- `fit(series)` → train/val 80/20 split, Adam+MSE, returns loss list.
- `predict_rolling(series, start_idx)` → refits every 21 days; returns `pd.Series` indexed at `[start_idx+1:]`.
- `save(path)` / `load(path)` persist model state_dict.

### LinearForecaster (OLS fallback)
- Ridge-regularised OLS (λ=1e-4); same `fit`/`predict_next`/`predict_rolling` interface.

## BBAPT Strategy (src/bbapt.py)

### BBAPTStrategy
- Mode selection: forecast > threshold → overconfidence; < -threshold → loss_aversion; else neutral.
- Threshold = 0.015 (1.5 %). NOT confirmed in paper — documented assumption.
- `apply()` returns `(final_weights, mode_str)`.

### BBAPTBacktester
- Requires `rl_agent.predict(obs: np.ndarray) -> np.ndarray` returning weights shape `(N,)`.
- At each date: get RL weights → unrealised returns proxy → forecast lookup → mode+overlay → net return with TC.
- TC = `transaction_cost * |Δw|_1` (L1 turnover cost).
- Returns DataFrame with per-ticker weights + mode_chosen, forecast, portfolio_return, cumulative_wealth.

### compute_market_return
- Equal-weighted (or weighted) composite return from `(T, N)` returns DataFrame.

## Markowitz Benchmark (src/markowitz.py)
Uses PyPortfolioOpt (`pypfopt`).

### markowitz_weights
- `mu = mean_historical_return(returns_data=True, frequency=252)`.
- `S = CovarianceShrinkage(returns_data=True, frequency=252).ledoit_wolf()`.
- `EfficientFrontier.max_sharpe(risk_free_rate=0.0)` then `clean_weights()`.
- Fallback to equal weights if <5 assets or optimisation fails.

### markowitz_backtest
- Rolling estimation window (default 60 days); rebalance every N days (default 1).
- TC applied only on rebalance dates.

### equal_weight_backtest
- 1/n_active per active asset each day; optional `active_mask` DataFrame.
- TC on every weight change.

## RL Portfolio Environment (src/environment.py)
Custom `gymnasium`-compatible environment. No library equivalent.

### PortfolioEnv
- **Observation**: `np.float32` array shape `(N*K + N,)` = flattened features (all K indicators × N assets)
  + per-asset cumulative unrealised returns since episode start.
- **Action**: raw logits `(N,)` → masked softmax → long-only weights summing to 1.
- **Reward**: `dot(weights, returns[t]) - transaction_cost * turnover`  (net daily return).
- **active_mask**: `(T, N)` bool; inactive assets forced to logit −1e9 before softmax.
- **Unrealised return update**: `ur = (1+ur) * (1+returns[t]) - 1` (compound from episode start).
- `compute_episode_return(env, policy_fn)` runs one full episode; returns compound − 1.

## RL Agents (src/models/)

### ActorNetwork (shared by A2C / A3C / DDPG)
- Trunk: `input → 320 → 160 → 80` (Tanh, geometric ω=2).
- Mean head: `Linear → tanh × 2` (bounded in (−2, 2)).
- Std head: `Linear → softplus + 1e-6` (strictly positive).
- Portfolio weights = `softmax(sampled_action)`.

### CriticNetwork (A2C / A3C state-value critic)
- `input → 64 → 16 → 4` (Tanh, geometric ω=4) → `Linear → ReLU`.
- Outputs V(s) ≥ 0.

### DDPGCriticNetwork (DDPG Q-network)
- Input = `cat([state, action])` where action = softmax(actor_mean).
- Same hidden sizes [64, 16, 4] + Tanh; **no ReLU** on output (Q can be negative).
- Enables proper DDPG policy-gradient: actor_loss = −Q(s, softmax(actor(s))).

### A2CAgent
- Gaussian policy: Normal(mean, std); log_prob summed over assets.
- Advantage: A = r + γ V(s') − V(s).
- Grad clipping: max_norm=0.5 for both actor and critic.
- `update(obs, actions, rewards, next_obs, dones)` takes pre-collected arrays.

### DDPGAgent
- Deterministic actor (uses mean only, no Gaussian sampling).
- Separate target networks; soft update τ=0.005 after every gradient step.
- ReplayBuffer: `deque(maxlen=10_000)`; `push/sample/__len__`.
- Exploration: additive Gaussian noise on logits; softmax gives normalised weights.
- Returns `None` from `update()` if buffer has < batch_size transitions.
- Actor loss: `−Q(s, softmax(actor_mean(s)))` via autograd through softmax.

### A3CAgent  (A3C-sync — no multiprocessing)
- Documented as: *"A3C implemented as synchronous parallel A2C (A3C-sync)"*.
- Same ActorNetwork + CriticNetwork as A2C (imported from `a2c.py`).
- `update_parallel(envs, steps)`: collects rollouts from each env sequentially,
  accumulates `(loss/n_workers).backward()` per worker, then one shared optimiser step.
- `train_on_env`: resets the same env `n_workers` times per epoch to simulate worker diversity.

### src/models/__init__.py
```python
from .a2c import A2CAgent
from .a3c import A3CAgent
from .ddpg import DDPGAgent
```

## Package Dependencies Added
- `torch` (CPU) — installed via `https://download.pytorch.org/whl/cpu`
- `PyPortfolioOpt` — installed via pip
- `gymnasium` — installed via pip

---

## Bug Fix: `pct_change().dropna()` Silent Row Loss (T6)

### Root Cause (two distinct manifestations of the same antipattern)

| File | Source | Mechanism |
|------|--------|-----------|
| exp3, exp4 (DJIA) | Late-entrant tickers (e.g. DOW added Apr-2019) | NaN until first listing date → `dropna(how='any')` strips *all* pre-listing rows |
| exp1, exp2 (crypto) | Synthetic data records price=0 for illiquid assets | `pct_change()` on 0 denominator → NaN → `dropna(how='any')` strips those rows |

In both cases `close.pct_change().dropna()` silently discards a large block of rows:
- DJIA: would lose every day before the latest-joining ticker's IPO (years of data)
- Crypto: 165 zero prices → 165 NaN cells scattered across the return matrix → 165 rows
  dropped even though the regime date ranges are fully covered

### Fix Applied (all four exp files)

```python
# BEFORE
close   = ohlcv["close"][tickers].ffill().dropna(how="all")
returns = close.pct_change().dropna()

# AFTER
close   = ohlcv["close"][tickers].replace(0, float("nan")).ffill().dropna(how="all")
returns = close.pct_change().iloc[1:].fillna(0.0)
```

Three changes in one line:
1. `.replace(0, float("nan"))` — converts illiquid-asset zero prices to NaN before ffill
   so they are replaced by the last valid price (eliminates the NaN-in-pct_change source).
2. `.iloc[1:]` — explicitly drops only the always-NaN first row (pct_change has no
   prior value), removing reliance on `dropna()` semantics.
3. `.fillna(0.0)` — treats any remaining NaN (late-entrant tickers before listing,
   or any surviving zero-price edge case) as a 0-return day; combined with the
   `active_mask` in DJIA experiments this is correct (inactive assets contribute 0).

### Verification
- **88/88 tests pass** after fix (no regressions)
- exp3 `original_2008_2019`: 1 762 train days, 1 258 test days (previously near-zero)
- exp3 `extended_2008_2024`: 2 768 train days, 1 382 test days
- exp4: both dynamic and fixed-SB universes produce full 2008-2024 coverage
- exp1/exp2: no date loss within each regime window

### Rule for Future Code
> Never write `pct_change().dropna()` on a DataFrame that may contain late-entrant
> or zero-price columns. Always use `pct_change().iloc[1:].fillna(0.0)` and handle
> inactive assets via an explicit `active_mask`.
