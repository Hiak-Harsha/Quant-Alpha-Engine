import { useEffect, useState } from "react";
import { api } from "../api";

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

  const corrColor = (v: number) => {
    if (v >= 0.7) return "rgba(16, 185, 129, 0.26)";
    if (v >= 0.3) return "rgba(16, 185, 129, 0.12)";
    if (v <= -0.3) return "rgba(244, 63, 94, 0.22)";
    return "transparent";
  };

  return (
    <div className="stack">
      <div className="panel">
        <h3>Tail Risk & Volatility Profile (126-Bar Rolling Window)</h3>
        <p className="muted">
          Historical annualized volatility, 95% Value-at-Risk (VaR), 95% Expected Shortfall (CVaR), and maximum drawdown
          for {universe}.
        </p>
        {loading && <div className="skeleton" style={{ height: "120px" }} aria-busy="true" aria-label="Loading portfolio risk metrics" />}
        {error && <div className="error-banner">{error}</div>}
        {!loading && riskRows.length > 0 && (
          <div className="table-wrap">
            <table className="data-table" aria-label="Tail Risk and Volatility Table">
              <thead>
                <tr>
                  <th>Instrument</th>
                  <th className="num">Ann. Vol %</th>
                  <th className="num">95% VaR (Bar)</th>
                  <th className="num">95% CVaR (ES)</th>
                  <th className="num">126-Bar Max DD</th>
                </tr>
              </thead>
              <tbody>
                {riskRows.map((r) => (
                  <tr key={r.ticker}>
                    <td className="mono">{r.ticker}</td>
                    <td className="num">{r.ann_vol_pct.toFixed(2)}%</td>
                    <td className="num down">{r.var_95_pct.toFixed(2)}%</td>
                    <td className="num down">{r.cvar_95_pct.toFixed(2)}%</td>
                    <td className="num down">{r.max_dd_126d_pct.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {riskRows.length > 0 && (
        <div className="panel">
          <h3>Portfolio Stress-Test Scenarios (Parametric Vol-Scaled Shock)</h3>
          <p className="muted">
            Estimated 1-day impact on each instrument under adverse macro shocks scaled by relative annualized volatility.
          </p>
          <div className="kpi-grid">
            {[
              { label: "Equity Crash (-5% Index)", mult: -0.05 },
              { label: "Volatility Spike (+30% VIX)", mult: -0.032 },
              { label: "INR Depreciation (+3% USD/INR)", mult: -0.018 },
            ].map((sc) => {
              const avgVol =
                riskRows.reduce((s, r) => s + r.ann_vol_pct, 0) / Math.max(1, riskRows.length);
              const estImpact = sc.mult * 100 * (avgVol / 18.0);
              return (
                <div className="metric-card" key={sc.label}>
                  <div className="metric-label">{sc.label}</div>
                  <div className="metric-value num dn">{estImpact.toFixed(2)}%</div>
                  <div className="metric-sub muted">Avg Universe Vol: {avgVol.toFixed(1)}%</div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {corrRows.length > 0 && (
        <div className="panel">
          <h3>Cross-Asset Return Correlation Matrix</h3>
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
        </div>
      )}
    </div>
  );
}
