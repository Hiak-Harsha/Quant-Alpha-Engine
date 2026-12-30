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

### 1. `intraday` (`18953` OOF / `6162` holdout rows, `158` features, Optuna-tuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **ElasticNet / Logistic Baseline** | -0.0281 | 49.53% (47.02%) | +2.51% | +0.00% | 0.000 | +0.00% | 0.000 | 0.0000 | 0.00% | No Edge vs Benchmark |
| **Classical Multi-Signal Quant** | 0.0234 | 51.91% (47.02%) | +4.89% | -0.03% | -0.008 | +0.26% | 0.108 | 0.0634 | -1.52% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0418 | 49.20% (47.02%) | +2.17% | -2.18% | -0.286 | -0.78% | -0.083 | 0.0412 | -8.77% | No Edge vs Benchmark |
| **Buy & Hold (Equal Weight)** | 0.0000 | 47.02% (47.02%) | +0.00% | -8.48% | -0.462 | +0.00% | 0.000 | 0.3488 | -20.62% | Benchmark (Not Rated) |
| **HistGBDT (Regularized Binned)** | -0.0085 | 50.54% (47.02%) | +3.52% | -6.92% | -0.966 | -7.24% | -0.770 | 0.0100 | -11.72% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | -0.0021 | 49.92% (47.02%) | +2.90% | -15.05% | -1.547 | -17.41% | -1.448 | 0.0024 | -19.40% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0148 | 51.23% (47.02%) | +4.21% | -12.02% | -1.791 | -15.13% | -1.881 | 0.0009 | -16.30% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | -0.0220 | 49.30% (47.02%) | +2.27% | -19.39% | -2.016 | -24.63% | -1.998 | 0.0006 | -24.25% | No Edge vs Benchmark |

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

### 4. `longterm` (`24944` OOF / `7670` holdout rows, `166` features, Optuna-tuned)
| Strategy | Rank IC | Hit % (Base %) | Hit Edge % | Return % | Sharpe | Alpha %/yr | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 62.57% (62.57%) | +0.00% | +453.59% | 1.450 | +0.00% | 0.000 | 0.9999 | -32.63% | Benchmark (Not Rated) |
| **Classical Multi-Signal Quant** | -0.0358 | 55.42% (62.57%) | -7.15% | +97.90% | 0.773 | -4.61% | -1.277 | 0.7011 | -35.01% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.1368 | 53.78% (62.57%) | -8.79% | +94.61% | 0.750 | -5.62% | -1.792 | 0.6834 | -31.41% | No Edge vs Benchmark |
| **HistGBDT (Regularized Binned)** | -0.1121 | 50.95% (62.57%) | -11.61% | +65.53% | 0.587 | -7.27% | -2.130 | 0.5194 | -32.15% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | -0.0772 | 47.67% (62.57%) | -14.90% | +54.68% | 0.577 | -3.85% | -0.906 | 0.5092 | -28.58% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | -0.1021 | 51.64% (62.57%) | -10.93% | +49.40% | 0.501 | -7.90% | -2.316 | 0.4299 | -28.98% | No Edge vs Benchmark |
| **ElasticNet / Logistic Baseline** | -0.1622 | 47.84% (62.57%) | -14.73% | +39.63% | 0.440 | -4.51% | -0.914 | 0.3657 | -31.31% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | -0.1376 | 48.70% (62.57%) | -13.87% | +15.71% | 0.225 | -9.86% | -2.569 | 0.1818 | -45.94% | No Edge vs Benchmark |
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
