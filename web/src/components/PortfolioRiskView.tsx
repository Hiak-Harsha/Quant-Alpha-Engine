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
        {loading && <div className="empty-state">Computing portfolio risk & correlation matrix...</div>}
        {error && <div className="error-banner">{error}</div>}
        {!loading && riskRows.length > 0 && (
          <div className="table-wrap">
            <table className="data-table">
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
