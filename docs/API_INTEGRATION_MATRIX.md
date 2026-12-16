# API Integration Matrix

| Method | Path | Purpose | Auth | Status |
|---|---|---|---|---|
| `GET` | `/api/health` | Liveness & loaded bundle status | Public | `IMPLEMENTED` |
| `GET` | `/api/config` | Universes, horizons, session status, fee schedule | Public | `IMPLEMENTED` |
| `GET` | `/api/scan` | Cross-sectional live market scan + verdict gating | Public (needs rate-limit) | `IMPLEMENTED` |
| `GET` | `/api/asset/{ticker}` | Full stock deep dive, SHAP drivers, scenario | Public | `IMPLEMENTED` |
| `GET` | `/api/asset/{ticker}/horizons` | Multi-horizon prediction matrix | Public | `IMPLEMENTED` |
| `GET` | `/api/backtest` | Walk-forward leaderboard, equity/drawdown curves | Public | `IMPLEMENTED` |
| `GET` | `/api/feeds/audit` | Data-quality audit & scored news stream | Public | `IMPLEMENTED` |
| `GET/POST` | `/api/paper/accounts` | List/create paper trading accounts | Needs isolation | `IMPLEMENTED` |
| `POST` | `/api/paper/accounts/{id}/reset` | Reset paper account balance & positions | Needs confirmation | `IMPLEMENTED` |
| `GET` | `/api/paper/portfolio` | Holdings, MTM P&L, order history | Needs auth | `IMPLEMENTED` |
| `POST` | `/api/paper/preview` | Pre-trade fee & cash validation | Public | `IMPLEMENTED` |
| `POST` | `/api/paper/order` | Execute simulated paper order | Needs auth | `IMPLEMENTED` |
| `POST` | `/api/paper/log-signals` | Log live predictions to `PaperLedger` | Public | `IMPLEMENTED` |
| `POST` | `/api/paper/evaluate` | Grade matured predictions in `PaperLedger` | Public | `IMPLEMENTED` |
| `GET` | `/api/paper/correlation` | Prediction vs realized market correlation | Public | `IMPLEMENTED` |
| `GET` | `/api/v1/models/registry` | Model registry, versions, calibration, drift | — | `NOT_IMPLEMENTED` |
| `GET` | `/api/v1/factors/registry` | Alpha factor IC, Rank IC, ablation, evidence | — | `NOT_IMPLEMENTED` |
| `GET` | `/api/v1/portfolio/risk` | Correlation matrix, CVaR, risk contribution | — | `NOT_IMPLEMENTED` |
| `POST` | `/api/v1/jobs/*` | Async background backtest/training jobs | — | `NOT_IMPLEMENTED` |
