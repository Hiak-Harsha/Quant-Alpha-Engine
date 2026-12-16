# Design System — Quant Alpha Engine

## 1. Design Tokens (`web/src/styles.css`)
- **Surfaces (Dark — Default)**:
  - `--bg-canvas`: `#090d16`
  - `--bg-surface`: `#0f1522`
  - `--bg-elevated`: `#161e2e`
  - `--border-subtle`: `#1e293b`
  - `--border-strong`: `#334155`
- **Surfaces (Light)**:
  - `--bg-canvas`: `#f8fafc`
  - `--bg-surface`: `#ffffff`
  - `--bg-elevated`: `#f1f5f9`
  - `--border-subtle`: `#e2e8f0`
  - `--border-strong`: `#cbd5e1`
- **Semantic Financial Colors**:
  - `--pos`: `#10b981` (bullish / profit / positive alpha — paired with `+` sign or ▲ icon, never color alone)
  - `--neg`: `#ef4444` (bearish / loss / drawdown — paired with `-` sign or ▼ icon)
  - `--warn`: `#f59e0b` (stale data / regime stress / gated)
  - `--accent`: `#0ea5e9` (active focus / primary action)
- **Typography**:
  - UI Sans: `"Inter", system-ui, -apple-system, sans-serif`
  - Numeric/Mono: `"JetBrains Mono", "Fira Code", ui-monospace, monospace` with `font-variant-numeric: tabular-nums`
- **Layout & Density**:
  - Sidebar width: `228px` (desktop), collapsible drawer on `< 1024px`.
  - Border radius: `4px`–`6px` (sharp institutional edges, no `16px+` pill cards).
  - Table row height: `34px` compact analytical density.
