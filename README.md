# Quant Alpha Engine

A multi-market (**India NSE/BSE** & **US NYSE/NASDAQ**) quantitative market intelligence, purged walk-forward backtesting, alpha-factor discovery, portfolio risk, and paper-trading platform.

---

## Architecture

```mermaid
flowchart LR
    D["Market & Macro Feeds<br/>(yfinance, FRED CSV, RSS)"] --> V["Feed Quality Validator<br/>(completeness, stale, OHLC)"]
    V --> F["Causal Feature Engine<br/>(178 features, GARCH(1,1),<br/>HMM Regimes, CS Ranks)"]
    F --> S["Purged Walk-Forward CV<br/>+ 15% Untouched Holdout"]
    S --> M["7-Model Zoo + In-Fold IC Pruning<br/>(cs_alpha, Ridge, XGBoost,<br/>LightGBM, ExtraTrees, MLP, Classical)"]
    M --> B["Portfolio & Cost Engine<br/>(Indian STT/Stamp/DP, US Fees,<br/>2.5% Rebalance Band, PassGate)"]
    B --> A["FastAPI v1 + Model Registry<br/>(Rate Limit, X-API-Key, SQLite)"]
    A --> U["React + PERSONA UI Terminal<br/>(TradingView Lightweight Charts,<br/>10 Workspaces, Cmd+K)"]
```

### Core Subsystems
- **Multi-Market Adapters (`src/quant_alpha/markets/`)**: `INDIA_MARKET` (`NSE`/`BSE`, `INR` `₹`, `Asia/Kolkata`, cash delivery long-only rules) and `US_MARKET` (`NYSE`/`NASDAQ`, `USD` `$`, `America/New_York`).
- **Causal Feature, Volatility & Regime Engine (`src/quant_alpha/features/`)**:
  - 178 strictly causal technical, range-based (Parkinson, Garman-Klass), expanding 1-step-ahead `GARCH(1,1)` volatility, cross-asset correlation/beta, cross-sectional peer-rank, and forward-filtered `GaussianHMM` regime features.
  - `registry.py` (`evaluate_feature_registry`): Measures cross-sectional Spearman Rank IC, IC IR, sign stability, and turnover proxy, classifying features into `STRONG_EVIDENCE` through `NO_INCREMENTAL_VALUE`.
- **Leakage-Resistant Validation & Model Zoo (`src/quant_alpha/models/`)**:
  - `PurgedWalkForwardSplit`, `PurgedKFoldSplit` (with both `purge_bars` and `embargo_bars`), and `split_chronological_holdout` (15% untouched final holdout).
  - Optuna tuning isolated to `tune_frac=0.40` (strictly prior to CV test folds).
  - In-fold causal Spearman IC feature pruning (`_select_causal_features`) inside each training fold.
  - 7 model families: `cs_alpha` (Cross-Sectional Factor Alpha: Residual Momentum + Reversal + Low-Vol + Isotonic calibration), `linear_ridge`, `xgboost`, `lightgbm`, `extra_trees`, `neural_mlp`, and `classical_quant`, plus `ModelRegistry` (`artifacts/registry.json`).
- **Realistic Backtesting & Portfolio Construction (`src/quant_alpha/backtest/`, `src/quant_alpha/portfolio/`)**:
  - Instrument-specific statutory transaction costs (`estimate_one_way_cost_rate`: Indian STT `0.10%`, stamp duty `0.015%`, NSE/SEBI/GST, DP `₹15.34`, US/crypto fees) + slippage + `2.5%` rebalance hysteresis band.
  - Benchmark-relative Newey-West HAC regression (`alpha_ann_pct`, `beta_to_bh`, `hac_t_stat`), Deflated Sharpe Ratio (`dsr_prob`), moving-block bootstrap 95% Sharpe CIs, and calibration metrics (`brier`, `log_loss`, `ece`).
  - Pre-registered `PassGateConfig` (`alpha_ann_pct > 0`, `HAC t >= 2.0`, `DSR >= 0.95`) automatically gates unvalidated directional signals (`NO EDGE / GATED`).
- **Multi-Market Paper Trading (`src/quant_alpha/paper/`)**:
  - Separate `india_inr_desk` (`INR`), `us_usd_desk` (`USD`), and `default_student` SQLite accounts with cross-market isolation, `MARKET`/`LIMIT`/`STOP` order validation, and spread/slippage simulation.
- **PERSONA UI + TradingView Terminal (`web/src/`)**:
  - Built on a **PERSONA UI** Personal Design Contract (`evaluate_design` score: **96.2 / 100**, Koyfin + TradingView references, warm archival light mode `#f6f5f1` default + dark mode toggle `#101216`, `Cmd/Ctrl+K` command palette, `Inter` + `JetBrains Mono` `tabular-nums`, TradingView `lightweight-charts` OHLCV candlesticks).
  - **10 Workspaces**: Market Radar, Stock Terminal, Prediction & Calibration Lab, Alpha Discovery Lab, Strategy & Backtest, Portfolio & Tail Risk, Paper Trading Desk, Model Observatory, Research Library, and Data Health & Fees.

---

## Out-of-Sample Walk-Forward Benchmark (`swing`, `1d -> 5d`, `india_market_gold_silver`)

Measured over `92,830` panel rows, `178` causal features, `40` canonical target assets, `15%` untouched holdout, in-fold causal IC feature pruning, `2.5%` rebalance hysteresis band, and full statutory Indian delivery costs (`--no-tune`):

| Strategy | Rank IC | Hit % (Base %) | Return % | Ann Vol % | Sharpe | Alpha %/yr | Beta | HAC t | DSR | Max DD % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Buy & Hold (Equal Weight)** | 0.0000 | 55.95% (55.95%) | +279.27% | 14.88% | 1.935 | 0.00% | 1.000 | 0.000 | 1.0000 | -15.15% | Benchmark (Not Rated) |
| **Buy & Hold (Vol-Matched)** | 0.0000 | 55.95% (55.95%) | +245.70% | 13.80% | 1.935 | 0.00% | 1.000 | 0.000 | 1.0000 | -14.11% | Benchmark (Not Rated) |
| **Classical Multi-Signal Quant** | 0.0004 | 52.25% (55.95%) | +249.63% | 14.79% | 1.832 | +1.51% | 0.888 | 0.513 | 0.9929 | -15.60% | No Edge vs Benchmark |
| **Cross-Sectional Factor Alpha (`cs_alpha`)** | 0.0061 | 50.52% (55.95%) | +193.33% | 14.59% | 1.604 | -1.45% | 0.864 | -0.458 | 0.9766 | -17.63% | No Edge vs Benchmark |
| **XGBoost (Depth-wise GBDT)** | 0.0252 | 52.20% (55.95%) | +122.49% | 12.79% | 1.362 | -3.21% | 0.717 | -0.944 | 0.9320 | -14.92% | No Edge vs Benchmark |
| **Ridge / Logistic Baseline** | 0.0311 | 52.81% (55.95%) | +140.69% | 14.68% | 1.316 | -5.83% | 0.873 | -1.682 | 0.9189 | -16.14% | No Edge vs Benchmark |
| **Meta-Ensemble (Blended)** | 0.0054 | 51.19% (55.95%) | +106.71% | 13.80% | 1.161 | -7.27% | 0.809 | -2.282 | 0.8549 | -18.02% | No Edge vs Benchmark |
| **LightGBM (Leaf-wise GBDT)** | 0.0051 | 50.94% (55.95%) | +100.32% | 13.33% | 1.149 | -6.08% | 0.743 | -1.739 | 0.8499 | -20.17% | No Edge vs Benchmark |
| **ExtraTrees Ensemble** | -0.0284 | 51.66% (55.95%) | +71.62% | 11.41% | 1.040 | -7.09% | 0.658 | -2.404 | 0.7900 | -17.48% | No Edge vs Benchmark |
| **Regularized Neural MLP** | 0.0113 | 50.68% (55.95%) | +69.79% | 14.73% | 0.820 | -11.20% | 0.809 | -2.836 | 0.6311 | -18.51% | No Edge vs Benchmark |

> None of the 7 models yet clears `PassGateConfig` (`alpha_ann_pct > 0`, `HAC t >= 2.0`, `DSR >= 0.95`) after real Indian delivery costs, so live directional verdicts remain honestly gated (`NO EDGE / GATED`, `0.0%` allocation).

---

## Quickstart

### 1. Install Backend & Frontend
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
cd web; npm install; npm run build; cd ..
```

### 2. Train & Benchmark
```powershell
.\.venv\Scripts\python.exe -m quant_alpha.cli train-backtest --horizon swing --universe india_market_gold_silver --no-tune
.\.venv\Scripts\python.exe -m quant_alpha.cli train-backtest --horizon next_day --universe india_market_gold_silver --no-tune
```

### 3. Launch Terminal Server
```powershell
.\.venv\Scripts\uvicorn.exe quant_alpha.api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser (`Ctrl+K` / `Cmd+K` for command palette).

### 4. Verification & Security Environment Variables
```powershell
.\.venv\Scripts\pytest.exe -v   # 30 unit, leakage, cost-parity & API tests
.\.venv\Scripts\ruff.exe check .
```
Optional security env vars in `.env`:
- `QUANT_ALPHA_CORS_ORIGINS`: Comma-separated allowed origins (defaults to localhost dev origins).
- `QUANT_ALPHA_API_KEY`: Enforces `X-API-Key` on mutating `POST/PUT/DELETE /api/*` routes when set.
- `QUANT_ALPHA_RATE_LIMIT_PER_MIN`: Per-IP sliding-window limit (default `180`).

## Documentation
See [docs/REVERSE_ENGINEERING_AUDIT.md](docs/REVERSE_ENGINEERING_AUDIT.md), [docs/PROJECT_MASTER.md](docs/PROJECT_MASTER.md), [docs/TASK_BOARD.md](docs/TASK_BOARD.md), [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md), and [docs/API_INTEGRATION_MATRIX.md](docs/API_INTEGRATION_MATRIX.md).

## License
MIT License — see [LICENSE](LICENSE).
