# Quant Alpha Engine — Project Master Plan & Governance

**Last Updated:** 2026-12-16
**Target Markets:** India (NSE, BSE) & United States (NYSE, NASDAQ)
**Primary Objective:** Transform Quant Alpha Engine into an evidence-driven, leakage-free, multi-market quantitative research and paper-trading platform.

## Non-Negotiable Principles
1. No model is automatically superior because it is newer or deeper.
2. No backtest is trustworthy without realistic, effective-dated execution & cost assumptions.
3. No random train/test split as primary financial validation; enforce chronological/purged/embargoed splits and an untouched final holdout.
4. No future information in historical features, regime labels, or news signals.
5. No live real-money order placement; paper trading remains strictly isolated.
6. Every feature, factor, and model must be classified by out-of-sample evidence (`IMPLEMENTED_AND_TESTED`, `EXPERIMENTAL`, `REJECTED_BY_EVIDENCE`, etc.).

## Phased Roadmap
- **P0 — Preserve & Audit**: Repository audit, environment provisioning, baseline tests, governance docs.
- **P1 — Data Correctness**: Market-specific adapters (India/US), canonical schemas, exchange calendars, data-quality scoring.
- **P2 — Validation & Quantitative Baselines**: Untouched holdout, `embargo_bars` + CPCV, probability calibration, statistical & ML baselines, multi-task targets.
- **P3 — Alpha & Feature Intelligence**: Feature Evidence Registry, IC/Rank-IC/decay/ablation engine.
- **P4 — Realistic Backtesting**: Unified India/US effective-dated cost model in `backtest/engine.py`, execution timing, bias checks.
- **P5 — Portfolio & Risk Engine**: Covariance/shrinkage, risk parity, CVaR, cross-market currency handling.
- **P6 — Paper-Trading Upgrade**: Separate INR/USD accounts, limit/stop orders, spread/slippage/partial fills, historical replay.
- **P7 — Advanced Modelling**: Regime-conditioned models, DL benchmarks (only if beating ML baselines), NLP event extraction.
- **P8 — Model Lifecycle & Monitoring**: Model registry, versioning, drift monitoring, rollback.
- **P9 & P10 — Frontend & Production Hardening**: Research terminal labs, API auth/rate limiting, E2E verification.
