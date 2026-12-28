# Quant Alpha Engine

A multi-market (**India NSE/BSE** & **US NYSE/NASDAQ**) quantitative market intelligence, purged walk-forward backtesting, alpha-factor discovery, portfolio risk, and paper/broker-routed trading platform.

> **Evidence-First Philosophy**: Quant Alpha Engine discovers, tests, explains, measures, and **honestly rejects** quantitative ideas using out-of-sample statistical evidence (`HAC t-stat`, `Deflated Sharpe Ratio`, `Rank IC`, and real statutory transaction costs). When no model beats its benchmark after costs, live directional signals are automatically gated (`NO EDGE / GATED`, `0.0%` allocation).

---

## Visual Tour (Apple × Google × Microsoft × J.P. Morgan Theme)

Clean institutional Light Mode (`#f8fafc` / `#ffffff`, Sovereign Cobalt `#1d4ed8`) and complementary Midnight Slate Dark Mode (`#0b0f17` / `#111827`, `#3b82f6`), `Inter` + `JetBrains Mono` (`tabular-nums`), `Cmd/Ctrl+K` command palette, `Cmd/Ctrl+B` collapsible sidebar, 1-click sector universe quick-chips, `LIVE 60s` auto-sync, sortable tables, and TradingView `lightweight-charts` OHLCV candlesticks across **10 specialized workspaces**.

| Market Radar & Overview | Stock Research Terminal |
| :---: | :---: |
| ![Market Radar](docs/images/market-radar.png) | ![Stock Terminal](docs/images/stock-terminal.png) |

| Alpha Discovery Lab | Strategy & Backtest Leaderboard |
| :---: | :---: |
| ![Alpha Discovery](docs/images/alpha-discovery.png) | ![Strategy & Backtest](docs/images/strategy-backtest.png) |

| Broker-Aware Paper Trading Desk (INR / USD) | Model Observatory (Dark Mode) |
| :---: | :---: |
| ![Paper Trading](docs/images/paper-trading.png) | ![Model Observatory Dark](docs/images/model-observatory-dark.png) |

---

## What the Application & Models Do

1. **Multi-Market Data & Feed Validation (`src/quant_alpha/data/`, `src/quant_alpha/markets/`)**:
   - Supports **India NSE/BSE** (`INR ₹`, `Asia/Kolkata`, CNC Delivery long-only & MIS Intraday rules) and **US NYSE/NASDAQ** (`USD $`, `America/New_York`) plus global commodities (`GLD`, `SLV`, `GC=F`, `SI=F`, `USO`), macro FRED series (`T10Y2Y`, `BAMLH0A0HYM2`, `DGS10`, `VIXCLS`, `DTWEXBGS`), and crypto (`BTC-USD`, `ETH-USD`).
   - **Multi-Source Point-in-Time Store (`data/pit_store.py`)**: SQLite-backed `ohlcv_pit`, `delivery_volume` (NSE Bhavcopy adapter), and historical `universe_membership` to support survivorship-free backtesting, plus atomic `.parquet` cache writes.
   - **Expanded & Sector-Specialized Universes (`config.py`)**: `india_nifty100_growth` (`120+` active/high-growth NSE + ETFs + bullion + crypto) plus 4 focused pockets: `india_it_leaders`, `india_bullion_rates`, `india_banking_fin`, and `india_auto_defense_infra`.
   - Enforces closed-bar filtering (`closed_bars_only=True`), 1-observation FRED publication-lag safety, and automated `assert_causal_features` leakage checks.

2. **Causal HFT-Inspired Microstructure, Volatility & Regime Engine (`src/quant_alpha/features/`)**:
   - **186–205 strictly causal features** across 4 horizons (plus corporate-action split sanitization, India institutional features in `india_institutional.py`, and geopolitical/macro shock features in `shock_events.py`):
     - **HFT Microstructure Proxies**: Bar-level Order Flow Imbalance (`ofi_clv_vol_5`, `ofi_clv_vol_20`), Kyle's Lambda price-impact (`kyle_lambda_20`), Corwin-Schultz effective bid-ask spread (`corwin_schultz_spread_10`), causal VWAP deviation (`vwap_dev_20`), and Amihud illiquidity (`amihud_illiq_20`).
     - **India Institutional & Derivatives Proxies**: `india_vix_level`, `india_vix_chg_5`, `india_vix_z21`, FII/USD-INR flow proxies (`india_fii_flow_proxy_5`, `india_fii_flow_proxy_21`), BankNifty-to-Nifty breadth (`india_breadth_momentum_10`), and Risk-Appetite Skew (`india_risk_appetite_21`).
     - **Live Groww L2 Order-Book Feed (`data/broker_feed.py`)**: `GET /api/v1/market/l2/{ticker}` computes real-time **OBI L1/L5**, **Micro-Price Deviation (bps)**, and **Spread (bps)** when `GROWW_ACCESS_TOKEN` is active.
     - **Statistical & Volatility Regimes**: Lo-MacKinlay Variance Ratios (`variance_ratio_5`, `variance_ratio_10`), 63-bar Rescaled-Range Hurst exponent (`hurst_proxy_63`), Jump-vs-Bipower Variation ratio (`jump_bipower_ratio`), expanding 1-step-ahead `GARCH(1,1)` conditional volatility (with corporate-action spike winsorization `v2-winsorized`), Parkinson/Garman-Klass range volatility, cross-asset rolling correlations/betas, cross-sectional peer ranks (`cs_rank_*`), and forward-filtered `GaussianHMM` regime probabilities.
   - **Alpha Factor Evidence Registry (`registry.py`) & Automated Factor Discovery Lab (`auto_discover.py`)**: Measures cross-sectional Spearman Rank IC, `IC IR`, sign stability, and lag-1 turnover proxy — honestly logging both accepted and rejected candidate alphas.

3. **Leakage-Resistant Walk-Forward Validation, Cross-Sectional Optuna Tuner & 9-Model Zoo (`src/quant_alpha/models/`)**:
   - **Validation Splits**: `PurgedWalkForwardSplit`, `PurgedKFoldSplit` (`purge_bars` + `embargo_bars`), and `split_chronological_holdout` (15% untouched final holdout).
   - **Automated Champion–Challenger Auto-Retrain (`autotrain.py`)**: Optuna-tuned scheduler (`tuner.py` optimizes per-date **cross-sectional Rank IC** with in-fold causal feature pruning) promotes & hot-reloads only when `IC`, `Sharpe`, `Alpha`, and `Max DD` all clear strict OOS gates. Optional Telegram/Discord promotion alerts (`alerts.py`).
   - **In-Fold Causal IC Feature Pruning**: `_select_causal_features` ranks and prunes features strictly inside CV, holdout, and production fits.
   - **9 Model Families**:
     - `linear_ridge`: **ElasticNet / Logistic Baseline** (L1/L2 shrinkage + winsorized `RobustScaler`)
     - `lightgbm`: **LightGBM** (Leaf-wise GBDT with L1/L2 regularization)
     - `xgboost`: **XGBoost** (Depth-wise GBDT with `min_child_weight=30`, `reg_lambda=8`)
     - `hist_gbdt`: **HistGBDT** (Histogram-binned regularized GBDT with early stopping)
     - `extra_trees`: **ExtraTrees Ensemble** (Subsampled randomized trees)
     - `neural_mlp`: **Regularized Neural MLP** (Early-stopping 2-layer perceptron)
     - `classical_quant`: **Classical Multi-Signal Quant** (Trend + Momentum + Mean-Reversion + Macro + HMM Regime)
     - `cs_alpha`: **Cross-Sectional & HFT Flow Alpha** (Residual Momentum + Reversal + Low-Vol + OFI + VWAP + Isotonic calibration)
     - `lgbm_rank_alpha`: **LightGBM Robust Huber Alpha** (Heavy-tail resistant Huber objective with strong L1/L2 regularization)

4. **Realistic Backtesting, Cost Parity & PassGate (`src/quant_alpha/backtest/`, `src/quant_alpha/portfolio/`)**:
   - Exact statutory Indian delivery (`CNC`) & intraday (`MIS`, used automatically for `intraday` backtests) charges (STT, Stamp Duty, NSE/SEBI, 18% GST, ₹15.34 DP sell charge) and US SEC/FINRA TAF fees + `2.5%` rebalance hysteresis band.
   - Benchmark-relative Newey-West HAC regression (`alpha_ann_pct`, `beta_to_bh`, `hac_t_stat`), Deflated Sharpe Ratio (`dsr_prob`), moving-block bootstrap 95% Sharpe CIs, and probability calibration (`brier`, `log_loss`, `ece`).
   - Pre-registered `PassGateConfig` (`alpha_ann_pct > 0`, `HAC t >= 2.0`, `DSR >= 0.95`) gates unproven directional signals (`NO EDGE / GATED`).

5. **Broker-Aware Paper Trading, Groww Live Profile & REST Order Routing (`src/quant_alpha/paper/`)**:
   - **7 Broker Profiles (`brokers.py`)**: **Groww**, **Zerodha Kite**, **Upstox**, **Angel One**, **Alpaca Markets**, **Interactive Brokers (IBKR)**, and **Quant Alpha Local Simulator**, supporting both **CNC Delivery** and **MIS Intraday** (with margin & MIS fee schedules) plus `MARKET`, `LIMIT`, `STOP`, and `BRACKET` orders.
   - **Groww Live Profile & In-App TOTP Exchange**: `GET /api/v1/paper/groww/live` inspects live Groww margins, holdings, and positions. Any user who clones the repo can enter their own Groww `auth-totp` API key + 6-digit TOTP (or `GROWW_TOTP_SECRET` for `pyotp` auto-refresh) directly in the Paper Trading UI (`POST /api/v1/paper/groww/exchange-totp`); credentials are stored only in the user's local gitignored `.env`.
   - **Live Broker REST Routing**: When `GROWW_ACCESS_TOKEN`, `ALPACA_API_KEY`/`ALPACA_SECRET_KEY`, `ZERODHA_API_KEY`/`ZERODHA_ACCESS_TOKEN`, or `UPSTOX_ACCESS_TOKEN` are set in `.env`, enabling **Broker API Route** submits orders directly to the broker's REST endpoint; otherwise executes cleanly in the local SQLite simulator.

---

## Out-of-Sample Walk-Forward Benchmarks

<!-- BENCHMARKS:START -->
> **Auto-synced from `artifacts/*/leaderboard.parquet`** via `scripts/sync_readme_benchmarks.py` — PassGate cleared: **`0 / 36`** model-horizon runs.

### 1. `intraday` (`39869` OOF / `11884` holdout rows, `209` features, default/untuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **ElasticNet / Logistic Baseline** | -0.0401 | 48.61% (47.30%) | +1.31% | +0.39% | 1.115 | +0.76% | 1.068 | 0.1798 | -0.18% | Marginal (Unproven Alpha) |
| **XGBoost (Depth-wise GBDT)** | 0.0551 | 52.04% (47.30%) | +4.75% | +3.47% | 0.947 | +8.38% | 1.052 | 0.1987 | -3.56% | Marginal (Unproven Alpha) |
| **Meta-Ensemble (Blended)** | 0.0425 | 51.98% (47.30%) | +4.68% | +3.55% | 0.810 | +9.31% | 0.994 | 0.1728 | -3.87% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0139 | 49.84% (47.30%) | +2.54% | -0.47% | -0.155 | +0.09% | 0.015 | 0.0515 | -2.48% | No Edge vs Benchmark |
| **Buy & Hold (Equal Weight)** | 0.0000 | 47.30% (47.30%) | +0.00% | -2.99% | -0.429 | +0.00% | 0.000 | 0.3780 | -8.96% | Benchmark (Not Rated) |
| **LightGBM (Leaf-wise GBDT)** | 0.0545 | 52.25% (47.30%) | +4.95% | -2.69% | -0.612 | -2.90% | -0.326 | 0.0253 | -6.58% | No Edge vs Benchmark |
| **Classical Multi-Signal Quant** | -0.0032 | 50.01% (47.30%) | +2.71% | -3.58% | -0.804 | -4.78% | -0.491 | 0.0155 | -8.20% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | 0.0221 | 50.95% (47.30%) | +3.65% | -7.86% | -1.820 | -13.01% | -1.427 | 0.0024 | -10.97% | No Edge vs Benchmark |

### 2. `next_day` (`123110` OOF / `38384` holdout rows, `205` features, Optuna-tuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 51.97% (51.97%) | +0.00% | +382.02% | 2.113 | +0.00% | 0.000 | 1.0000 | -18.46% | Benchmark (Not Rated) |
| **Classical Multi-Signal Quant** | 0.0084 | 50.92% (51.97%) | -1.05% | +192.41% | 1.578 | -3.64% | -1.117 | 0.9593 | -20.24% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | 0.0938 | 53.20% (51.97%) | +1.23% | +61.67% | 1.193 | +1.04% | 0.283 | 0.8367 | -9.56% | No Edge vs Benchmark |
| **ElasticNet / Logistic Baseline** | 0.0923 | 53.70% (51.97%) | +1.73% | +62.14% | 1.162 | -1.10% | -0.312 | 0.8147 | -14.03% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0939 | 54.21% (51.97%) | +2.24% | +53.54% | 1.046 | -2.45% | -0.725 | 0.7411 | -9.37% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | 0.0915 | 54.08% (51.97%) | +2.11% | +46.56% | 0.978 | -2.46% | -0.733 | 0.6850 | -10.46% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | 0.0926 | 54.05% (51.97%) | +2.09% | +41.44% | 0.957 | -1.80% | -0.578 | 0.6742 | -10.82% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | 0.0733 | 52.86% (51.97%) | +0.89% | +40.57% | 0.892 | -1.87% | -0.526 | 0.6203 | -9.06% | No Edge vs Benchmark |

### 3. `swing` (`46710` OOF / `14650` holdout rows, `205` features, default/untuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **ElasticNet / Logistic Baseline** | -0.0320 | 55.94% (55.94%) | +0.00% | +280.91% | 1.943 | +1.20% | 1.293 | 0.9958 | -15.88% | Marginal (Unproven Alpha) |
| **Buy & Hold (Equal Weight)** | 0.0000 | 55.94% (55.94%) | +0.00% | +264.16% | 1.878 | +0.00% | 0.000 | 1.0000 | -15.15% | Benchmark (Not Rated) |
| **Classical Multi-Signal Quant** | 0.0044 | 52.25% (55.94%) | -3.69% | +245.59% | 1.800 | +1.87% | 0.632 | 0.9901 | -14.95% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0350 | 52.55% (55.94%) | -3.39% | +127.27% | 1.321 | -5.28% | -1.907 | 0.9108 | -16.27% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | 0.0338 | 52.17% (55.94%) | -3.78% | +113.74% | 1.301 | -4.39% | -1.519 | 0.9021 | -15.66% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | 0.0476 | 52.70% (55.94%) | -3.25% | +114.53% | 1.273 | -4.87% | -1.610 | 0.8926 | -17.41% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | 0.0368 | 52.40% (55.94%) | -3.54% | +118.63% | 1.260 | -5.52% | -1.887 | 0.8881 | -17.05% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0221 | 51.73% (55.94%) | -4.22% | +98.08% | 1.131 | -6.77% | -2.188 | 0.8270 | -20.95% | No Edge vs Benchmark |

### 4. `longterm` (`63996` OOF / `20444` holdout rows, `205` features, default/untuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 58.75% (58.75%) | +0.00% | +334.93% | 1.388 | +0.00% | 0.000 | 0.9996 | -35.62% | Benchmark (Not Rated) |
| **ElasticNet / Logistic Baseline** | -0.0816 | 58.75% (58.75%) | +0.00% | +276.68% | 1.355 | +0.02% | 0.015 | 0.9714 | -32.01% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0039 | 57.44% (58.75%) | -1.30% | +252.43% | 1.198 | -2.59% | -1.654 | 0.9341 | -36.73% | No Edge vs Benchmark |
| **Classical Multi-Signal Quant** | -0.0381 | 51.72% (58.75%) | -7.03% | +179.85% | 1.125 | -0.58% | -0.184 | 0.9088 | -32.69% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | -0.0081 | 55.44% (58.75%) | -3.31% | +194.84% | 1.082 | -3.69% | -1.653 | 0.8905 | -36.72% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | 0.0217 | 55.00% (58.75%) | -3.75% | +180.24% | 1.016 | -4.61% | -2.077 | 0.8595 | -37.11% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | 0.0337 | 54.66% (58.75%) | -4.09% | +174.85% | 1.002 | -4.72% | -1.934 | 0.8519 | -35.63% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | 0.0000 | 54.53% (58.75%) | -4.22% | +159.11% | 0.953 | -5.59% | -2.511 | 0.8212 | -36.17% | No Edge vs Benchmark |
<!-- BENCHMARKS:END -->

---

## Quickstart

### 1. Install Backend & Frontend
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
cd web; npm install; npm run build; cd ..
```

### 2. Train All 4 Horizons
```powershell
foreach ($h in @("intraday", "next_day", "swing", "longterm")) {
    .\.venv\Scripts\python.exe -m quant_alpha.cli train-backtest --horizon $h --universe diversified_all --no-tune
}
```

### 3. Launch Terminal Server
```powershell
.\.venv\Scripts\uvicorn.exe quant_alpha.api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** (`Ctrl+K` / `Cmd+K` for command palette).

### 4. Verification, Auto-Sync Benchmarks & Broker / Security Env Vars
```powershell
.\.venv\Scripts\pytest.exe -v   # 45 unit, leakage, autotrain, PIT store, factor lab, tuner, MCP, alerts, universe & API tests
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe scripts\sync_readme_benchmarks.py --check
```
Champion–Challenger auto-retraining supports Optuna tuning & the expanded `india_nifty100_growth` universe:
```powershell
POST /api/v1/models/autotrain/run?horizon=next_day&universe=india_nifty100_growth&tune=true&n_trials=12
POST /api/v1/models/autotrain/schedule/start?interval_hours=168&universe=india_nifty100_growth&tune=true&n_trials=12
```

### 5. One-Command Docker Launch
```bash
docker compose up --build
```
Open **`http://127.0.0.1:8000`**.

### 6. Connect as a Local MCP Server (Claude / Cursor / Antigravity)
```json
{
  "mcpServers": {
    "quant-alpha-engine": {
      "command": "python",
      "args": ["-m", "quant_alpha.mcp_server"]
    }
  }
}
```
Exposes read-only tools: `get_passgate_status`, `get_model_leaderboard`, `list_universes`, `get_autotrain_status`, `get_discovered_factors`, and `get_pit_store_status`.
Optional `.env` variables (never committed — `.env` and `*.db`/`*.sqlite` are gitignored):
- `GROWW_API_KEY`, `GROWW_TOTP_SECRET`, `GROWW_ACCESS_TOKEN` (Groww Trade API v1 live profile, TOTP session exchange & order routing)
- `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (Alpaca Paper/Live REST order routing)
- `ZERODHA_API_KEY`, `ZERODHA_ACCESS_TOKEN` (Zerodha Kite Connect REST order routing)
- `UPSTOX_ACCESS_TOKEN` (Upstox v2 REST order routing)
- `QUANT_ALPHA_CORS_ORIGINS`, `QUANT_ALPHA_API_KEY`, `QUANT_ALPHA_RATE_LIMIT_PER_MIN`

## License
MIT License — see [LICENSE](LICENSE).
