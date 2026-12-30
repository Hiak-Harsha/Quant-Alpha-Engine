# Quant Alpha Engine

A multi-market (**India NSE/BSE** & **US NYSE/NASDAQ**) quantitative research, purged walk-forward ML backtesting, multimodal feature engineering, and paper/broker-routed trading platform.

> **Evidence-First**: Models are evaluated out-of-sample with `HAC t-stat`, `Deflated Sharpe Ratio`, `Rank IC`, and statutory transaction costs. Unproven directional signals are automatically gated (`NO EDGE / GATED`).

---

## Visual Tour

Institutional Light & Dark themes, `Cmd/Ctrl+K` command palette, `Cmd/Ctrl+B` collapsible sidebar, sector universe quick-chips, `LIVE 60s` sync, sortable tables, and interactive TradingView `lightweight-charts` OHLCV candlesticks (`1D`–`MAX`, live crosshair HUD, `SMA20`/`SMA50`/`EMA12`/`VWAP` overlays, fullscreen expand).

| Market Radar & Overview | Stock Research Terminal |
| :---: | :---: |
| ![Market Radar](docs/images/market-radar.png) | ![Stock Terminal](docs/images/stock-terminal.png) |

| Alpha Discovery Lab | Strategy & Backtest Leaderboard |
| :---: | :---: |
| ![Alpha Discovery](docs/images/alpha-discovery.png) | ![Strategy & Backtest](docs/images/strategy-backtest.png) |

| Broker-Aware Paper Trading Desk | Model Observatory (Dark Mode) |
| :---: | :---: |
| ![Paper Trading](docs/images/paper-trading.png) | ![Model Observatory Dark](docs/images/model-observatory-dark.png) |

---

## Core Architecture

- **Data & Point-in-Time Store (`src/quant_alpha/data/`, `db.py`)**: NSE/BSE, US equities, commodities, crypto, FRED macro (`T10Y2Y`, `BAMLH0A0HYM2`, `DGS10`, `VIXCLS`, `DTWEXBGS`), SQLite PIT store, optional Groww L2 book feed, ESG store (`esg_feed.py`), and historical news sentiment loader (`historical_news_feed.py`). All SQLite stores use **WAL mode**, `busy_timeout=5000`, `foreign_keys=ON`, and composite indexes.
- **Causal Features (`src/quant_alpha/features/`)**: 200+ leakage-checked features — technicals, HFT microstructure proxies (OFI, Kyle's λ, Corwin-Schultz spread, VWAP, Amihud), GARCH(1,1), Hurst, forward-filtered `GaussianHMM` regimes, India institutional/VIX proxies, geopolitical shock tags, strictly lagged news sentiment, and publication-lagged ESG features.
- **Validation & 9-Model Zoo (`src/quant_alpha/models/`)**: `PurgedWalkForwardSplit`, `PurgedKFoldSplit`, untouched chronological holdout, in-fold causal feature pruning, cross-sectional Rank-IC Optuna tuning, and Champion–Challenger auto-retrain across `linear_ridge`, `lightgbm`, `xgboost`, `hist_gbdt`, `extra_trees`, `neural_mlp`, `classical_quant`, `cs_alpha`, and `lgbm_rank_alpha`.
- **Backtesting, Archive & Paper Trading (`backtest/`, `paper/`)**: Statutory Indian CNC/MIS & US fees, `PassGate` gating, liquidity-aware slippage estimation, daily equity snapshots (`sim_equity_snapshots`), **Prediction Archive & Post-Mortem Lab** (`GET /api/v1/predictions/archive`, `POST /api/v1/predictions/archive/{id}/note` with SHAP drivers, sentiment & review tags), and 7 broker profiles with optional REST routing.
- **Operations (`scripts/`)**: Detached daemon launcher (`run_server_daemon.pyw`), daily refresh + auto-archiver (`daily_refresh.py`), multimodal ablation study runner (`run_ablation_study.py`), and README benchmark sync (`sync_readme_benchmarks.py`).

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

### 3. `swing` (`123768` OOF / `38537` holdout rows, `146` features, Optuna-tuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 55.69% (55.69%) | +0.00% | +365.87% | 2.070 | +0.00% | 0.000 | 1.0000 | -18.54% | Benchmark (Not Rated) |
| **Classical Multi-Signal Quant** | 0.0157 | 52.44% (55.69%) | -3.25% | +216.98% | 1.877 | +0.99% | 0.337 | 0.9937 | -14.33% | No Edge vs Benchmark |
| **ElasticNet / Logistic Baseline** | -0.0387 | 55.69% (55.69%) | +0.00% | +170.69% | 1.692 | -2.55% | -1.024 | 0.9834 | -15.49% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0006 | 52.66% (55.69%) | -3.03% | +140.63% | 1.618 | -1.98% | -0.707 | 0.9734 | -12.76% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | 0.0020 | 52.49% (55.69%) | -3.19% | +48.29% | 1.222 | -2.26% | -1.027 | 0.8724 | -8.27% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | -0.0008 | 53.22% (55.69%) | -2.47% | +49.05% | 1.146 | -2.82% | -1.062 | 0.8383 | -10.92% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | -0.0180 | 50.52% (55.69%) | -5.17% | +71.66% | 1.064 | -6.72% | -2.136 | 0.7875 | -18.34% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0466 | 52.42% (55.69%) | -3.27% | +46.64% | 1.010 | -5.40% | -2.274 | 0.7531 | -11.74% | No Edge vs Benchmark |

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

### 4. Verification & Multimodal Ablation
```powershell
.\.venv\Scripts\pytest.exe -v   # 49 unit, leakage, ESG, sentiment, WAL, archive & API tests
.\.venv\Scripts\ruff.exe check src scripts tests
.\.venv\Scripts\python.exe scripts\sync_readme_benchmarks.py --check
.\.venv\Scripts\python.exe scripts\run_ablation_study.py --horizon next_day --universe india_it_leaders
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
