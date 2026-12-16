# Quant Alpha Engine

A multi-market (**India NSE/BSE** & **US NYSE/NASDAQ**) quantitative market intelligence, purged walk-forward backtesting, alpha-factor discovery, portfolio risk, and paper-trading platform.

> **Evidence-First Philosophy**: Quant Alpha Engine discovers, tests, explains, measures, and **honestly rejects** quantitative ideas using out-of-sample statistical evidence (`HAC t-stat`, `Deflated Sharpe Ratio`, `Rank IC`, and real statutory transaction costs). When no model beats its benchmark after costs, live directional signals are automatically gated (`NO EDGE / GATED`, `0.0%` allocation).

---

## Visual Tour (PERSONA UI + TradingView Terminal)

Built on a **PERSONA UI** Personal Design Contract (`evaluate_design` score: **96.2 / 100**), featuring a warm archival light mode (`#f6f5f1`) default, dark mode toggle (`#101216`), `Inter` + `JetBrains Mono` (`tabular-nums`), `Cmd/Ctrl+K` command palette, and TradingView `lightweight-charts` OHLCV candlesticks across **10 specialized workspaces**.

| Market Radar & Overview | Stock Research Terminal |
| :---: | :---: |
| ![Market Radar](docs/images/market-radar.png) | ![Stock Terminal](docs/images/stock-terminal.png) |

| Alpha Discovery Lab | Strategy & Backtest Leaderboard |
| :---: | :---: |
| ![Alpha Discovery](docs/images/alpha-discovery.png) | ![Strategy & Backtest](docs/images/strategy-backtest.png) |

| Simulated Paper Trading Desk (INR / USD) | Model Observatory (Dark Mode) |
| :---: | :---: |
| ![Paper Trading](docs/images/paper-trading.png) | ![Model Observatory Dark](docs/images/model-observatory-dark.png) |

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

1. **Multi-Market Adapters (`src/quant_alpha/markets/`)**:
   - `INDIA_MARKET` (`NSE`/`BSE`, `INR` `₹`, `Asia/Kolkata`, cash delivery long-only rules, statutory STT `0.10%`, stamp duty `0.015%`, NSE/SEBI/GST, DP `₹15.34`).
   - `US_MARKET` (`NYSE`/`NASDAQ`, `USD` `$`, `America/New_York`, US/crypto fee schedule).
   - Cross-market universe support (`india_market_gold_silver`, `us_equities`, `diversified_all`).

2. **Causal Feature, Volatility & Regime Engine (`src/quant_alpha/features/`)**:
   - **178 strictly causal features**: technical momentum/mean-reversion, range-based volatility estimators (Parkinson, Garman-Klass), expanding 1-step-ahead `GARCH(1,1)` conditional volatility, cross-asset rolling correlation/beta, cross-sectional peer-rank factors, and forward-filtered `GaussianHMM` regime probabilities (`Low-Vol Bull`, `Normal / Chop`, `High-Vol Crisis`).
   - **Publication-Lag & Causal Guardrails**: FRED macro series enforce 1-observation publication lag safety; automated `assert_causal_features` checks prevent future leakage.
   - **Alpha Factor Evidence Registry (`registry.py`)**: `evaluate_feature_registry` measures out-of-fold cross-sectional Spearman Rank IC, IC Information Ratio (`IC IR`), sign stability, and turnover proxy, classifying each factor from `STRONG_EVIDENCE` down to `NO_INCREMENTAL_VALUE`.

3. **Leakage-Resistant Validation & 7-Model Zoo (`src/quant_alpha/models/`)**:
   - **Validation Splits**: `PurgedWalkForwardSplit`, `PurgedKFoldSplit` (with both `purge_bars` and `embargo_bars`), and `split_chronological_holdout` (15% untouched final holdout).
   - **Hyperparameter Isolation**: Optuna tuning is strictly isolated to `tune_frac=0.40` prior to CV test folds.
   - **In-Fold Causal IC Pruning**: `_select_causal_features` ranks and prunes features strictly inside each training fold using causal Spearman Rank IC.
   - **7 Model Families**: `cs_alpha` (Cross-Sectional Factor Alpha: Residual Momentum + Reversal + Low-Vol + Isotonic calibration), `linear_ridge`, `xgboost`, `lightgbm`, `extra_trees`, `neural_mlp`, and `classical_quant`, tracked via `ModelRegistry` (`artifacts/registry.json`).

4. **Realistic Backtesting, Portfolio Construction & PassGate (`src/quant_alpha/backtest/`, `src/quant_alpha/portfolio/`)**:
   - **Cost & Turnover Control**: Instrument-specific statutory transaction costs (`estimate_one_way_cost_rate`) + slippage + `2.5%` rebalance hysteresis band to suppress noise turnover.
   - **Statistical Significance**: Benchmark-relative Newey-West HAC regression (`alpha_ann_pct`, `beta_to_bh`, `hac_t_stat`), Deflated Sharpe Ratio (`dsr_prob`), moving-block bootstrap 95% Sharpe confidence intervals, and probability calibration metrics (`brier`, `log_loss`, `ece`).
   - **Pre-Registered `PassGateConfig`**: Requires `alpha_ann_pct > 0`, `HAC t >= 2.0`, and `DSR >= 0.95` net of all fees; unvalidated directional signals are automatically gated (`NO EDGE / GATED`).

5. **Multi-Market Paper Trading & Forward Grading (`src/quant_alpha/paper/`)**:
   - Separate `india_inr_desk` (`INR`), `us_usd_desk` (`USD`), and `default_student` SQLite accounts with cross-market isolation, `MARKET`/`LIMIT`/`STOP` order validation, and spread/slippage simulation.
   - Closed-bar signal logger & forward maturity grader (`paper-log` / `paper-eval`) that scores realized Pearson `r`, Spearman Rank IC, and hit rate against actual market returns.

6. **10-Workspace Quant Terminal (`web/src/`)**:
   - **Intelligence**: Market Radar, Stock Terminal (TradingView OHLCV + ATR guardrails + 5-part "Why This Signal?" evidence breakdown + What-If Risk Calculator).
   - **Quantitative Lab**: Prediction & Calibration Lab, Alpha Discovery Lab (Rank IC + Global `|SHAP|`), Strategy & Backtest Leaderboard (OOS equity curves + cost-netted metrics).
   - **Execution & Risk**: Portfolio & Tail Risk (CVaR, stress regimes, correlation), Paper Trading Desk.
   - **Governance**: Model Observatory & Registry, Research Library, Data Health & Fees.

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

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -e .
cd web && npm install && npm run build && cd ..
```

### 2. Train & Benchmark
```powershell
.\.venv\Scripts\python.exe -m quant_alpha.cli train-backtest --horizon swing --universe india_market_gold_silver --no-tune
.\.venv\Scripts\python.exe -m quant_alpha.cli train-backtest --horizon next_day --universe india_market_gold_silver --no-tune
```

### 3. Live Scan, Single-Asset Predict & Paper Trading
```powershell
.\.venv\Scripts\python.exe -m quant_alpha.cli scan --horizon swing --universe india_market_gold_silver
.\.venv\Scripts\python.exe -m quant_alpha.cli predict --ticker GOLDBEES.NS --all-horizons
.\.venv\Scripts\python.exe -m quant_alpha.cli paper-log --universe india_market_gold_silver --horizons swing,next_day --refresh
.\.venv\Scripts\python.exe -m quant_alpha.cli paper-eval
```

### 4. Launch Terminal Server
```powershell
.\.venv\Scripts\uvicorn.exe quant_alpha.api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser (`Ctrl+K` / `Cmd+K` for command palette).

### 5. Verification & Security Environment Variables
```powershell
.\.venv\Scripts\pytest.exe -v   # Unit, leakage, cost-parity & API tests
.\.venv\Scripts\ruff.exe check .
```
Optional security env vars in `.env`:
- `QUANT_ALPHA_CORS_ORIGINS`: Comma-separated allowed origins (defaults to localhost dev origins).
- `QUANT_ALPHA_API_KEY`: Enforces `X-API-Key` on mutating `POST/PUT/DELETE /api/*` routes when set.
- `QUANT_ALPHA_RATE_LIMIT_PER_MIN`: Per-IP sliding-window limit (default `180`).

---

## Documentation
- [docs/REVERSE_ENGINEERING_AUDIT.md](docs/REVERSE_ENGINEERING_AUDIT.md) — Codebase audit & identified quantitative gaps
- [docs/PROJECT_MASTER.md](docs/PROJECT_MASTER.md) — Target architecture & engineering roadmap
- [docs/TASK_BOARD.md](docs/TASK_BOARD.md) — Implementation & verification task ledger
- [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md) — PERSONA UI tokens, typography & layout contract
- [docs/API_INTEGRATION_MATRIX.md](docs/API_INTEGRATION_MATRIX.md) — FastAPI v1 routes & data contracts

## License
MIT License — see [LICENSE](LICENSE).
