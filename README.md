# Quant Alpha Engine

A multi-market (**India NSE/BSE** & **US NYSE/NASDAQ**) quantitative market intelligence, purged walk-forward backtesting, alpha-factor discovery, portfolio risk, and paper/broker-routed trading platform.

> **Evidence-First Philosophy**: Quant Alpha Engine discovers, tests, explains, measures, and **honestly rejects** quantitative ideas using out-of-sample statistical evidence (`HAC t-stat`, `Deflated Sharpe Ratio`, `Rank IC`, and real statutory transaction costs). When no model beats its benchmark after costs, live directional signals are automatically gated (`NO EDGE / GATED`, `0.0%` allocation).

---

## Visual Tour (Apple × Google × Microsoft × J.P. Morgan Theme)

Clean institutional Light Mode (`#f8fafc` / `#ffffff`, Sovereign Cobalt `#1d4ed8`) and complementary Midnight Slate Dark Mode (`#0b0f17` / `#111827`, `#3b82f6`), `Inter` + `JetBrains Mono` (`tabular-nums`), `Cmd/Ctrl+K` command palette, `LIVE 60s` auto-sync, and TradingView `lightweight-charts` OHLCV candlesticks across **10 specialized workspaces**.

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
   - Enforces closed-bar filtering (`closed_bars_only=True`), 1-observation FRED publication-lag safety, and automated `assert_causal_features` leakage checks.

2. **Causal HFT-Inspired Microstructure, Volatility & Regime Engine (`src/quant_alpha/features/`)**:
   - **186–197 strictly causal features** across 4 horizons (plus corporate-action split sanitization & India institutional features in `india_institutional.py`):
     - **HFT Microstructure Proxies**: Bar-level Order Flow Imbalance (`ofi_clv_vol_5`, `ofi_clv_vol_20`), Kyle's Lambda price-impact (`kyle_lambda_20`), Corwin-Schultz effective bid-ask spread (`corwin_schultz_spread_10`), causal VWAP deviation (`vwap_dev_20`), and Amihud illiquidity (`amihud_illiq_20`).
     - **India Institutional & Derivatives Proxies**: `india_vix_level`, `india_vix_chg_5`, `india_vix_z21`, FII/USD-INR flow proxies (`india_fii_flow_proxy_5`, `india_fii_flow_proxy_21`), BankNifty-to-Nifty breadth (`india_breadth_momentum_10`), and Risk-Appetite Skew (`india_risk_appetite_21`).
     - **Live Groww L2 Order-Book Feed (`data/broker_feed.py`)**: `GET /api/v1/market/l2/{ticker}` computes real-time **OBI L1/L5**, **Micro-Price Deviation (bps)**, and **Spread (bps)** when `GROWW_ACCESS_TOKEN` is active.
     - **Statistical & Volatility Regimes**: Lo-MacKinlay Variance Ratios (`variance_ratio_5`, `variance_ratio_10`), 63-bar Rescaled-Range Hurst exponent (`hurst_proxy_63`), Jump-vs-Bipower Variation ratio (`jump_bipower_ratio`), expanding 1-step-ahead `GARCH(1,1)` conditional volatility (with corporate-action spike winsorization `v2-winsorized`), Parkinson/Garman-Klass range volatility, cross-asset rolling correlations/betas, cross-sectional peer ranks (`cs_rank_*`), and forward-filtered `GaussianHMM` regime probabilities.
   - **Alpha Factor Evidence Registry (`registry.py`)**: Measures out-of-fold Spearman Rank IC, IC Information Ratio (`IC IR`), sign stability, and turnover proxy.

3. **Leakage-Resistant Walk-Forward Validation & 8-Model Zoo (`src/quant_alpha/models/`)**:
   - **Validation Splits**: `PurgedWalkForwardSplit`, `PurgedKFoldSplit` (`purge_bars` + `embargo_bars`), and `split_chronological_holdout` (15% untouched final holdout).
   - **In-Fold Causal IC Feature Pruning**: `_select_causal_features` ranks and prunes features strictly inside each training fold.
   - **8 Model Families**:
     - `linear_ridge`: **ElasticNet / Logistic Baseline** (L1/L2 shrinkage + winsorized `RobustScaler`)
     - `lightgbm`: **LightGBM** (Leaf-wise GBDT with L1/L2 regularization)
     - `xgboost`: **XGBoost** (Depth-wise GBDT with `min_child_weight=30`, `reg_lambda=8`)
     - `hist_gbdt`: **HistGBDT** (Histogram-binned regularized GBDT with early stopping)
     - `extra_trees`: **ExtraTrees Ensemble** (Subsampled randomized trees)
     - `neural_mlp`: **Regularized Neural MLP** (Early-stopping 2-layer perceptron)
     - `classical_quant`: **Classical Multi-Signal Quant** (Trend + Momentum + Mean-Reversion + Macro + HMM Regime)
     - `cs_alpha`: **Cross-Sectional & HFT Flow Alpha** (Residual Momentum + Reversal + Low-Vol + OFI + VWAP + Isotonic calibration)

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

### 1. `intraday` (`india_market_gold_silver`, 40 target assets, `1H -> 4H`, `104,108` rows, `197` features — MIS fees + Split Sanitizer + Cost-Conviction Filter)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Meta-Ensemble (Blended)** | **0.0563** | **52.39%** (47.69%) | **+4.70%** | **+5.89%** | **1.620** | **+12.94%** | **1.704** | 0.1977 | **-2.37%** | Marginal (Unproven Alpha) |
| **ExtraTrees Ensemble** | 0.0263 | 51.35% (47.69%) | +3.66% | +3.58% | 1.374 | +7.68% | 1.318 | 0.1456 | -1.93% | Marginal (Unproven Alpha) |
| **ElasticNet / Logistic Baseline** | -0.0293 | 48.91% (47.69%) | +1.22% | +0.43% | 1.322 | +0.84% | 1.134 | 0.0368 | -0.08% | Marginal (Unproven Alpha) |
| **XGBoost (Depth-wise GBDT)** | 0.0557 | 52.84% (47.69%) | +5.15% | +2.91% | 0.847 | +7.27% | 0.927 | 0.0814 | -3.91% | No Edge vs Benchmark |
| **Buy & Hold (Equal Weight)** | 0.0000 | 47.69% (47.69%) | 0.00% | -3.31% | -0.478 | 0.00% | 0.000 | 0.3645 | -8.96% | Benchmark (Not Rated) |

> Highlighted turnaround on `intraday`: before the split sanitizer, India institutional features, MIS fee schedule, and cost-conviction filter, `intraday` scored `alpha = -46.19%/yr` (`HAC t = -2.90`). After those upgrades, it improved to **`alpha = +12.94%/yr` (`Sharpe = 1.620`, `HAC t = 1.704`, `Max DD = -2.37%`)** — honestly gated just below `HAC t >= 2.00`.

### 2. `next_day` (`india_market_gold_silver`, 40 target assets, `1D -> 1D`, `93,033` rows, `193` features)
| Strategy | Rank IC | Hit % (Base %) | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 52.33% (52.33%) | +268.42% | 1.890 | 0.00% | 0.000 | 1.0000 | -15.15% | Benchmark (Not Rated) |
| **Classical Multi-Signal Quant** | 0.0047 | 50.93% (52.33%) | +211.73% | 1.581 | -0.64% | -0.185 | 0.9576 | -19.78% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | 0.0168 | 51.87% (52.33%) | +38.89% | 0.714 | -4.24% | -0.972 | 0.4587 | -10.72% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | **0.0378** | 51.62% (52.33%) | +31.26% | 0.554 | -8.22% | -2.008 | 0.3241 | -15.06% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0212 | 51.16% (52.33%) | +22.81% | 0.454 | -8.14% | -2.021 | 0.2502 | -18.86% | No Edge vs Benchmark |

### 3. `swing` (`india_market_gold_silver`, 40 target assets, `1D -> 5D`, `92,873` rows, `193` features)
| Strategy | Rank IC | Hit % (Base %) | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 55.94% (55.94%) | +265.40% | 1.883 | 0.00% | 0.000 | 1.0000 | -15.15% | Benchmark (Not Rated) |
| **ElasticNet / Logistic Baseline** | -0.0306 | 55.94% (55.94%) | +254.03% | 1.843 | -0.40% | -0.453 | 0.9925 | -15.36% | No Edge vs Benchmark |
| **Classical Multi-Signal Quant** | 0.0050 | 52.25% (55.94%) | +246.83% | 1.800 | **+1.81%** | 0.608 | 0.9901 | -15.09% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | **0.0290** | 52.28% (55.94%) | +123.06% | 1.325 | -3.98% | -1.286 | 0.9127 | -16.26% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0114 | 51.27% (55.94%) | +85.42% | 1.024 | -8.68% | -3.063 | 0.7617 | -19.10% | No Edge vs Benchmark |

> Top SHAP drivers on `swing` included the new India institutional features: `india_fii_flow_proxy_21` (#3) and `india_vix_z21` (#9). Per-asset highlights: `INFY.NS` (`IC 0.1442`, `alpha +2.86%/yr`, `HAC t 2.650`, `Sharpe 1.290`) and `HCLTECH.NS` (`IC 0.1131`, `alpha +1.99%/yr`, `HAC t 1.966`, `Sharpe 1.309`).

### 4. `longterm` (`india_market_gold_silver`, 40 target assets, `1D -> 21D`, `136,052` rows, `193` features)
| Strategy | Rank IC | Hit % (Base %) | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 58.76% (58.76%) | +330.76% | 1.380 | 0.00% | 0.000 | 0.9996 | -35.62% | Benchmark (Not Rated) |
| **ElasticNet / Logistic Baseline** | -0.0818 | 58.76% (58.76%) | +290.48% | 1.345 | -0.05% | -0.037 | 0.9698 | -33.96% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0196 | 57.20% (58.76%) | +218.23% | 1.204 | -1.96% | -1.279 | 0.9380 | -32.73% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | **0.0327** | 54.98% (58.76%) | +170.58% | 0.961 | -5.53% | -2.219 | 0.8276 | -36.17% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0025 | 56.28% (58.76%) | +198.24% | 1.076 | -4.04% | -2.248 | 0.8882 | -37.14% | No Edge vs Benchmark |

> Top SHAP drivers on `longterm` included `fred_dgs10` (#1), `fred_dtwexbgs` (#2), `fred_t10y2y` (#3), `india_vix_z21` (#6), and `india_vix_level` (#12).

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

### 4. Verification & Broker / Security Env Vars
```powershell
.\.venv\Scripts\pytest.exe -v   # 37 unit, leakage, opening-gap, geo-shock, multi-quote, broker & API tests
.\.venv\Scripts\ruff.exe check .
```
Optional `.env` variables (never committed — `.env` and `*.db`/`*.sqlite` are gitignored):
- `GROWW_API_KEY`, `GROWW_TOTP_SECRET`, `GROWW_ACCESS_TOKEN` (Groww Trade API v1 live profile, TOTP session exchange & order routing)
- `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (Alpaca Paper/Live REST order routing)
- `ZERODHA_API_KEY`, `ZERODHA_ACCESS_TOKEN` (Zerodha Kite Connect REST order routing)
- `UPSTOX_ACCESS_TOKEN` (Upstox v2 REST order routing)
- `QUANT_ALPHA_CORS_ORIGINS`, `QUANT_ALPHA_API_KEY`, `QUANT_ALPHA_RATE_LIMIT_PER_MIN`

## License
MIT License — see [LICENSE](LICENSE).
