import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { FocusableTableCard } from "./FocusModal";

interface Props {
  horizon: string;
  universe: string;
}

export function PortfolioRiskView({ horizon, universe }: Props) {
  const [tickers, setTickers] = useState<string[]>([]);
  const [corrRows, setCorrRows] = useState<Array<Record<string, string | number>>>([]);
  const [riskRows, setRiskRows] = useState<
    Array<{ ticker: string; ann_vol_pct: number; var_95_pct: number; cvar_95_pct: number; max_dd_126d_pct: number }>
  >([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"sizing" | "stress" | "corr">("sizing");
  const [capital, setCapital] = useState(100000);

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .getPortfolioRisk(horizon, universe)
      .then((res) => {
        setTickers(res.tickers ?? []);
        setCorrRows(res.correlation ?? []);
        setRiskRows(res.risk_metrics ?? []);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [horizon, universe]);

  const sizedRows = useMemo(() => {
    if (riskRows.length === 0) return [];
    const invVols = riskRows.map((r) => 1 / Math.max(r.ann_vol_pct, 1.0));
    const totalInv = invVols.reduce((a, b) => a + b, 0);
    return riskRows
      .map((r, i) => {
        const weightPct = (invVols[i] / Math.max(totalInv, 1e-8)) * 100;
        return {
          ...r,
          risk_parity_wt_pct: weightPct,
          suggested_alloc: (capital * weightPct) / 100,
        };
      })
      .sort((a, b) => b.risk_parity_wt_pct - a.risk_parity_wt_pct);
  }, [riskRows, capital]);

  const avgVol = useMemo(
    () => (riskRows.length ? riskRows.reduce((s, r) => s + r.ann_vol_pct, 0) / riskRows.length : 0),
    [riskRows]
  );
  const avgCvar = useMemo(
    () => (riskRows.length ? riskRows.reduce((s, r) => s + r.cvar_95_pct, 0) / riskRows.length : 0),
    [riskRows]
  );
  const worstDd = useMemo(
    () => (riskRows.length ? Math.min(...riskRows.map((r) => r.max_dd_126d_pct)) : 0),
    [riskRows]
  );

  const corrColor = (v: number) => {
    if (v >= 0.7) return "rgba(16, 185, 129, 0.28)";
    if (v >= 0.3) return "rgba(16, 185, 129, 0.12)";
    if (v <= -0.3) return "rgba(244, 63, 94, 0.24)";
    return "transparent";
  };

  return (
    <div className="stack">
      <div className="panel" style={{ padding: "0.75rem 1rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem", alignItems: "center" }}>
          <div>
            <strong>Portfolio Risk &amp; Sizing</strong>{" "}
            <span className="muted" style={{ fontSize: "0.82rem" }}>
              — Measures tail risk (VaR/CVaR), diversification, and inverse-volatility position weights for <code>{universe}</code>.
            </span>
          </div>
          <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
            <button type="button" className={tab === "sizing" ? "btn btn-primary" : "btn"} onClick={() => setTab("sizing")} style={{ fontSize: "0.78rem", padding: "5px 10px" }}>
              Tail Risk &amp; Sizing
            </button>
            <button type="button" className={tab === "stress" ? "btn btn-primary" : "btn"} onClick={() => setTab("stress")} style={{ fontSize: "0.78rem", padding: "5px 10px" }}>
              Stress Tests
            </button>
            <button type="button" className={tab === "corr" ? "btn btn-primary" : "btn"} onClick={() => setTab("corr")} style={{ fontSize: "0.78rem", padding: "5px 10px" }}>
              Correlation Matrix
            </button>
          </div>
        </div>
      </div>

      {loading && <div className="skeleton" style={{ height: "120px" }} aria-busy="true" aria-label="Loading portfolio risk metrics" />}
      {error && <div className="error-banner">{error}</div>}

      {!loading && riskRows.length > 0 && (
        <div className="kpi-grid">
          <div className="metric-card">
            <div className="metric-label">Avg Annualized Vol</div>
            <div className="metric-value num">{avgVol.toFixed(1)}%</div>
            <div className="metric-sub muted">{riskRows.length} instruments</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Avg 95% CVaR (Tail ES)</div>
            <div className="metric-value num dn">{avgCvar.toFixed(2)}%</div>
            <div className="metric-sub muted">Expected loss in worst 5% bars</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Worst 126-Bar Drawdown</div>
            <div className="metric-value num dn">{worstDd.toFixed(2)}%</div>
            <div className="metric-sub muted">Peak-to-trough tail risk</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Capital to Size</div>
            <input
              type="number"
              min={1000}
              step={10000}
              value={capital}
              onChange={(e) => setCapital(Math.max(0, Number(e.target.value)))}
              style={{ width: "130px", marginTop: "0.2rem" }}
            />
          </div>
        </div>
      )}

      {!loading && tab === "sizing" && sizedRows.length > 0 && (
        <div className="panel">
          <FocusableTableCard title="Tail Risk & Inverse-Vol Position Sizing" subtitle={`${sizedRows.length} instruments · Capital ${capital.toLocaleString()}`}>
            <div className="table-wrap">
              <table className="data-table" aria-label="Tail Risk and Sizing Table">
                <thead>
                  <tr>
                    <th>Instrument</th>
                    <th className="num">Ann. Vol %</th>
                    <th className="num">95% VaR</th>
                    <th className="num">95% CVaR (ES)</th>
                    <th className="num">126-Bar Max DD</th>
                    <th className="num">Inv-Vol Wt %</th>
                    <th className="num">Suggested Alloc</th>
                  </tr>
                </thead>
                <tbody>
                  {sizedRows.map((r) => (
                    <tr key={r.ticker}>
                      <td className="mono">{r.ticker}</td>
                      <td className="num">{r.ann_vol_pct.toFixed(2)}%</td>
                      <td className="num down">{r.var_95_pct.toFixed(2)}%</td>
                      <td className="num down">{r.cvar_95_pct.toFixed(2)}%</td>
                      <td className="num down">{r.max_dd_126d_pct.toFixed(2)}%</td>
                      <td className="num" style={{ fontWeight: 700 }}>{r.risk_parity_wt_pct.toFixed(1)}%</td>
                      <td className="num">{r.suggested_alloc.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </FocusableTableCard>
        </div>
      )}

      {!loading && tab === "stress" && riskRows.length > 0 && (
        <div className="panel">
          <h3>Portfolio Stress-Test Scenarios (Parametric Vol-Scaled Shock)</h3>
          <p className="muted">
            Estimated 1-day portfolio impact under adverse macro shocks scaled by relative annualized volatility.
          </p>
          <div className="kpi-grid">
            {[
              { label: "Equity Crash (-5% Index)", mult: -0.05 },
              { label: "Volatility Spike (+30% VIX)", mult: -0.032 },
              { label: "INR Depreciation (+3% USD/INR)", mult: -0.018 },
              { label: "Liquidity Crunch (-8% Shock)", mult: -0.08 },
            ].map((sc) => {
              const estImpactPct = sc.mult * 100 * (avgVol / 18.0);
              const estLoss = (capital * estImpactPct) / 100;
              return (
                <div className="metric-card" key={sc.label}>
                  <div className="metric-label">{sc.label}</div>
                  <div className="metric-value num dn">{estImpactPct.toFixed(2)}%</div>
                  <div className="metric-sub muted">
                    Est. P&amp;L: {estLoss.toLocaleString(undefined, { maximumFractionDigits: 0 })} on {capital.toLocaleString()}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {!loading && tab === "corr" && corrRows.length > 0 && (
        <div className="panel">
          <FocusableTableCard title="Cross-Asset Return Correlation Matrix" subtitle="Green = co-moving · Red = natural hedge / inverse">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Ticker</th>
                    {tickers.map((t) => (
                      <th key={t} className="num mono">
                        {t}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {corrRows.map((row) => (
                    <tr key={String(row.ticker)}>
                      <td className="mono">{String(row.ticker)}</td>
                      {tickers.map((t) => {
                        const val = Number(row[t] ?? 0);
                        return (
                          <td key={t} className="num" style={{ background: corrColor(val) }}>
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </FocusableTableCard>
        </div>
      )}
    </div>
  );
}
