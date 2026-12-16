# Quant Alpha Engine — Reverse-Engineering & Technical Audit

**Audit Date:** 2026-12-16
**Repository:** `Hiak-Harsha/Quant-Alpha-Engine`
**Scope:** Full-stack source audit (`src/quant_alpha`, `web/`, `tests/`, `reports/phase0_results.md`)

---

## 1. Architecture Summary

Quant Alpha Engine is a Python 3.11+ (`FastAPI` + `scikit-learn`/`lightgbm`/`xgboost`/`arch`/`hmmlearn`) and React 18 / TypeScript (`Vite` + `Recharts`) quantitative market analysis and paper-trading application.

### Pipeline Lifecycle
1. **Ingestion**: `yfinance` OHLCV (`market_feed.py`), FRED public CSV macro series (`macro_feed.py`), and 8 RSS feeds (`news_feed.py`).
2. **Validation**: `validator.py` checks completeness, stale bars, OHLC consistency, and extreme jumps (>45%).
3. **Feature Engineering**: `technical.py`, `volatility.py` (RV, Parkinson, Garman-Klass, causal expanding GARCH(1,1)), `cross_asset.py`, `cross_sectional.py`, `regime.py` (3-state causal `GaussianHMM` forward filter).
4. **Training & Validation**: `tuner.py` (Optuna TPE on earliest 60% timestamps) → `PurgedWalkForwardSplit` (5 expanding folds) → 6 model families (`linear_ridge`, `lightgbm`, `xgboost`, `extra_trees`, `neural_mlp`, `classical_quant`) + causal fold-by-fold Ridge/IC ensemble (`ensemble.py`).
5. **Backtesting & Portfolio**: `backtest/engine.py` (staggered H-bar tranche holding, flat bps cost, `construct.py` constraint projection) + `metrics.py` (Newey-West HAC alpha/t-stat, moving-block bootstrap Sharpe CI, Deflated Sharpe Ratio, `PassGateConfig`).
6. **Live Inference & Paper Trading**: `predictor.py` (blends VADER `FIN_LEXICON` news at 15% weight, applies `PassGateConfig`), `paper/ledger.py` (prediction maturity grading), `paper/simulator.py` + `paper/costs.py` (cash delivery BUY/SELL with itemized Indian STT/stamp/GST/DP fees).

---

## 2. Existing Model & Data-Source Inventory

| Component | Implementation | Location |
|---|---|---|
| Market OHLCV | `yfinance.Ticker.history(auto_adjust=True, actions=False)` + 1h backfill | `src/quant_alpha/data/market_feed.py` |
| Macro Series | FRED CSV (`T10Y2Y`, `BAMLH0A0HYM2`, `DGS10`, `VIXCLS`, `DTWEXBGS`) | `src/quant_alpha/data/macro_feed.py` |
| News & Sentiment | `feedparser` (8 RSS feeds) + VADER + `FIN_LEXICON` | `src/quant_alpha/data/news_feed.py`, `features/sentiment.py` |
| Models | `linear_ridge`, `lightgbm`, `xgboost`, `extra_trees`, `neural_mlp`, `classical_quant`, `ensemble`, `GaussianHMM` | `src/quant_alpha/models/zoo.py`, `ensemble.py`, `features/regime.py` |
| Current OOS Status | Swing Meta-Ensemble: +145.46% vs B&H +155.46% (HAC t=0.881, DSR=0.9619); Intraday: -1.68% (HAC t=0.212). All horizons gated (`NO EDGE / GATED`). | `reports/phase0_results.md` |

---

## 3. Deficiency Register

| ID | Severity | Module / File | Evidence & Consequence | Recommended Correction | Required Tests |
|---|---|---|---|---|---|
| **DEF-01** | Critical | `data/market_feed.py`, `config.py` | Single free `yfinance` source; static `UNIVERSES` (survivorship bias); no corporate-action or delisted-asset store. | Add market-specific adapters (India/US), instrument master, corporate-action & delisting schemas. | Adapter contract, adjustment & calendar tests. |
| **DEF-02** | Critical | `models/tuner.py`, `models/ensemble.py` | Optuna tunes on first 60% of timeline while `PurgedWalkForwardSplit` starts at 42%; `final_models` fits on 100% of data with no untouched final holdout. | Enforce strict 3-way chronological split (train/tune → walk-forward CV → untouched final holdout). | Zero-overlap holdout isolation test. |
| **DEF-03** | High | `models/validation.py` | `embargo_bars` is stored in `PurgedWalkForwardSplit.__init__` but never applied in `split()`. | Implement `embargo_bars` and add `PurgedKFold` / `CombinatorialPurgedCV`. | Purge + embargo gap tests across all splitters. |
| **DEF-04** | High | `reports/phase0_results.md` | All candidate models have negative or statistically insignificant net alpha vs Buy & Hold (`HAC t < 2.0`). | Build Alpha Discovery & Feature Evidence Registry (IC, Rank IC, ablation, decay) and task-specific baselines. | Factor IC, ablation, and baseline-gate tests. |
| **DEF-05** | High | `models/zoo.py`, `features/pipeline.py` | Uncalibrated `predict_proba`; no ECE/reliability metrics; single binary `fwd_ret > 0` direction label without cost band. | Add walk-forward probability calibration (isotonic/Platt), ECE/Brier/log-loss, and multi-task targets. | Calibration & multi-task target tests. |
| **DEF-06** | High | `backtest/engine.py`, `paper/costs.py`, `paper/simulator.py` | Backtest uses flat `5 bps` (`tx_cost_bps + slippage_bps`) while `costs.py` models ~20+ bps Indian delivery STT/stamp/DP; simulator lacks spread/slippage/limit orders and separate India/US accounts. | Unify effective-dated India & US cost schedules across backtest and paper simulator; add spread, slippage, limit/stop orders, and isolated INR/USD accounts. | Cost-parity tests; limit/partial-fill/rejection tests. |
| **DEF-07** | Medium | `predictor.py`, `features/sentiment.py` | Live VADER news blended at 15% weight without historical OOF backtest validation. | Gate live news blending behind validated event-study/OOF evidence. | Inference parity tests. |
| **DEF-08** | Medium | `features/pipeline.py` | 169+ features filtered only by `isna().mean() < 0.45`; no IC/redundancy/ablation registry. | Build `FEATURE_EVIDENCE_REGISTRY` with automated IC, stability, and ablation classification. | Registry & ablation tests. |
| **DEF-09** | Medium | `models/ensemble.py` | `save_ensemble_artifacts` overwrites `ensemble_bundle.joblib` in-place; no versioning, lifecycle states, drift monitoring, or rollback. | Implement versioned Model Registry with lifecycle states and rollback. | Promotion/rollback & drift tests. |
| **DEF-10** | Medium | `features/cross_asset.py`, `data/market_feed.py` | Coarse binary Asia/US lag and naive `tz_localize(None)` without exchange-holiday calendars. | Add NSE/BSE & NYSE/NASDAQ exchange-calendar adapters and UTC-aware bar alignment. | Cross-timezone & holiday alignment tests. |
| **DEF-11** | Medium | `api/app.py` | `CORS allow_origins=["*"]`, no auth, no RBAC, no rate limiting. | Add API key auth, rate limiting, and audit logging. | API auth & rate-limit tests. |
| **DEF-12** | Low | `pyproject.toml`, `web/package.json` | `.venv` and `web/node_modules` not provisioned in fresh clone. | Provision `.venv` and `node_modules` and verify `pytest`, `ruff`, `npm run build`. | Full CI suite pass. |
