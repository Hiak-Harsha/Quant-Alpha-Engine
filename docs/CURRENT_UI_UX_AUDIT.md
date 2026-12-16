# Current UI/UX Audit — Quant Alpha Engine

**Audit Date:** 2026-12-16
**Target:** `web/src/` (React 18 + TypeScript + Vite + Recharts) and `app.py` (Legacy Streamlit)

## 1. Existing Frontend Architecture
- **Entry & Shell**: `web/src/App.tsx` renders a sticky topbar (`QUANT ALPHA // TERMINAL`) with universe/horizon selectors and a 5-tab pill bar (`Market Radar & Tomorrow`, `Signal Deep Dive & Why`, `Paper Trading Simulator`, `Alpha Proof & Backtest`, `Guide, Fees & Data Health`).
- **Styling**: `web/src/styles.css` (337 lines) uses dark slate/navy variables (`#070b14` bg, `#0f1626` surface, `#38bdf8` accent) with `linear-gradient(180deg, #111827 0%, #0b1220 100%)` metric cards and `border-radius: 10px`.
- **Data Fetching**: `web/src/api.ts` uses raw `fetch` (`reqJson`) with no request deduplication, no query caching, no cancellation (`AbortController`), and no retry/timeout handling.

## 2. UI/UX & Product Deficiencies
1. **No Global Market Context (India vs US vs Cross-Market)**: Universe dropdown mixes `india_market_gold_silver`, `us_equities`, `top_talked_leaders` without switching currency symbols (`₹` vs `$`), exchange calendars, or market session clocks.
2. **Missing Core Quantitative Workspaces**:
   - No **Alpha Discovery Laboratory** (IC, Rank IC, turnover, decay, ablation, feature evidence registry).
   - No **Model Observatory** (model registry, versions, calibration curves, drift, lifecycle status).
   - No **Portfolio & Risk Laboratory** (correlation matrix, CVaR/expected shortfall, exposure breakdown, stress scenarios).
   - No **Research Library** (papers, hypotheses, evidence ratings, rejected approaches).
3. **No Command Palette or Global Symbol Search**: Users cannot jump quickly to an instrument (`Cmd/Ctrl+K`) or switch views via keyboard.
4. **Generic Card Aesthetics**: Gradient-filled rounded KPI cards (`metric-card`) reduce information density and create visual noise.
5. **No Light/Dark Theme Parity**: Only a single dark theme exists; institutional research workflows benefit from crisp, high-contrast dark and light modes.
6. **Paper Trading UX Gaps**: Single `default_student` account in `PaperDeskView.tsx`; no separate India (INR) vs US (USD) accounts, no order-type selector (Market/Limit/Stop), and no explicit simulation/disclaimer banner on every order ticket.
7. **Data Freshness & Error Boundaries**: No global data-freshness indicator or React error boundary isolating tab crashes.
