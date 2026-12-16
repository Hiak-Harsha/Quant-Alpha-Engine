# Implementation Status & Task Board

**Status Legend:** `IMPLEMENTED_AND_TESTED` | `IMPLEMENTED` | `PARTIALLY_IMPLEMENTED` | `EXPERIMENTAL` | `RESEARCH_ONLY` | `BLOCKED_BY_EXTERNAL_DEPENDENCY` | `NOT_IMPLEMENTED` | `REJECTED_BY_EVIDENCE` | `DEFERRED`

| ID | Priority | Task / Requirement | Location | Status | Acceptance Criteria |
|---|---|---|---|---|---|
| **T-001** | P0 | Reverse-engineering & technical audit | `docs/REVERSE_ENGINEERING_AUDIT.md`, `CURRENT_UI_UX_AUDIT.md` | `IMPLEMENTED` | All modules audited, 12 deficiencies documented with evidence |
| **T-002** | P0 | Provision `.venv`, `node_modules`, run baseline tests | `pyproject.toml`, `web/package.json` | `IMPLEMENTED_AND_TESTED` | `pytest -v`, `ruff check .`, `npm run build` pass |
| **T-003** | P2/P0 | Fix `embargo_bars`, add `PurgedKFold` & untouched final holdout | `src/quant_alpha/models/validation.py`, `ensemble.py`, `tuner.py` | `IMPLEMENTED_AND_TESTED` | Zero overlap between tune, CV, and holdout; unit tests pass |
| **T-004** | P4 | Unify effective-dated India/US cost model in `backtest/engine.py` | `src/quant_alpha/paper/costs.py`, `src/quant_alpha/backtest/engine.py` | `IMPLEMENTED_AND_TESTED` | Backtest applies instrument-specific STT/stamp/SEBI/GST/US fees & compares gross vs net |
| **T-005** | P1 | Market adapters (India NSE/BSE & US NYSE/NASDAQ), instrument master, exchange calendars | `src/quant_alpha/markets/adapter.py` | `IMPLEMENTED_AND_TESTED` | Explicit market/exchange/currency/calendar metadata & unit tests |
| **T-006** | P2 | Calibration metrics (`ECE`, `log_loss`) & predictive evaluation | `src/quant_alpha/backtest/metrics.py` | `IMPLEMENTED_AND_TESTED` | ECE/Brier/LogLoss metrics tested |
| **T-007** | P3 | Alpha Factor Discovery & Feature Evidence Registry | `src/quant_alpha/features/registry.py`, `web/src/components/AlphaDiscoveryView.tsx` | `IMPLEMENTED_AND_TESTED` | Automated IC, Rank IC, turnover, evidence classification |
| **T-008** | P6 | Multi-market Paper Trading (separate INR/USD accounts, spread/slippage, limit/stop orders) | `src/quant_alpha/paper/simulator.py` | `IMPLEMENTED_AND_TESTED` | Separate India/US accounts, limit/stop & slippage tested |
| **T-009** | P8 | Versioned Model Registry & Lifecycle | `src/quant_alpha/models/registry.py`, `web/src/components/ModelObservatoryView.tsx` | `IMPLEMENTED_AND_TESTED` | Lifecycle states, promotion/deprecation, API + UI |
| **T-010** | P9 | Institutional Terminal Shell, Market Selector, `Cmd+K`, Dark/Light Themes, Portfolio Risk View | `web/src/App.tsx`, `styles.css`, `PortfolioRiskView.tsx` | `IMPLEMENTED` | TypeScript + Vite build passes; visual/E2E QA pending |
| **T-011** | P10 | API security (auth, CORS restriction, rate limiting) | `src/quant_alpha/api/app.py` | `IMPLEMENTED_AND_TESTED` | Auth/rate-limit middleware & tests pass |
