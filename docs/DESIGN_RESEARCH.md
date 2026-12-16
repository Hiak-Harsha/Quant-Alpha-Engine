# Design Research — Financial & Analytical Product Benchmarks

## 1. Products Examined & Adopted Patterns

| Reference | Domain | Strong Patterns to Adopt | Weak Patterns to Avoid |
|---|---|---|---|
| **Bloomberg Terminal / Koyfin** | Institutional Research | High information density, tabular numerals, crisp hairline borders (`1px`), keyboard-first symbol switching, clear separation of raw market data vs derived analytics | Overwhelming 1990s-style neon-on-black clutter or unstyled ASCII tables |
| **TradingView** | Charting & Market Interaction | Clean multi-timeframe price/volume layouts, crosshair tooltips, explicit OHLCV readouts, uncluttered toolbar | Overcrowded drawing toolbars for non-discretionary quant workflows |
| **Linear** | Workflow & Command UI | `Cmd+K` command palette, crisp typography hierarchy, restrained monochrome/slate surfaces, keyboard shortcuts, instant state feedback | Over-minimalism that hides critical numeric precision |
| **Stripe Dashboard** | Data Presentation & API Clarity | Clear status badges, structured tables with right-aligned numbers, explicit timestamps, clean empty/error states | Excessive whitespace or marketing-style hero cards |
| **Grafana** | Observability & Monitoring | Time-series health panels, data-freshness/latency/drift status indicators, threshold-colored alerts | Dense ungrouped metric walls without narrative hierarchy |
| **Zerodha Kite / Interactive Brokers** | India & US Execution | Explicit currency (`₹` / `$`), itemized statutory charges (STT, Stamp, GST, DP, SEC/FINRA), clear order ticket validation before submission | Mixing live-money and paper-trading affordances |

## 2. Proposed Design Direction: "Institutional Precision"
- **Aesthetic**: Crisp architectural grid with 1px hairline borders, flat high-contrast surfaces (no decorative gradients or glassmorphism), and `tabular-nums` monospace alignment for all prices, returns, IC, Sharpe, and P&L values.
- **Navigation**: Persistent left rail (collapsible on tablet/mobile) grouped into **Intelligence** (Overview, Stock Terminal), **Quantitative Lab** (Prediction Lab, Alpha Discovery, Strategy & Backtest), **Execution & Risk** (Portfolio & Risk, Paper Trading), and **Governance** (Model Observatory, Research Library, Data Health & Fees).
- **Global Topbar**: Market Selector (`India NSE/BSE` | `US NYSE/NASDAQ` | `Cross-Market`), Global `Cmd+K` Instrument/Action Search, Live Session Clock (`IST` / `EST`), Data Freshness Pill, and Theme Toggle (Dark / Light).
