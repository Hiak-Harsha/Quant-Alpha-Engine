import { useEffect, useState } from "react";
import { FocusableTableCard } from "./FocusModal";

interface ScreenerRow {
  ticker: string;
  short_name?: string | null;
  sector?: string | null;
  pe_trailing?: number | null;
  pb_ratio?: number | null;
  roe_pct?: number | null;
  debt_to_equity?: number | null;
  profit_margin_pct?: number | null;
  revenue_growth_pct?: number | null;
  dividend_yield_pct?: number | null;
  beta?: number | null;
  edge_scorecard?: { edge_score: number; tier: string; highlights: string[] };
}

const PRESET_LABELS: Array<[string, string]> = [
  ["quality_compounders", "Quality Compounders"],
  ["value_plus_quality", "Value + Quality"],
  ["low_leverage_growth", "Low-Leverage Growth"],
  ["low_vol_stability", "Low-Vol Dividend"],
];

interface Props {
  onSelectTicker: (ticker: string) => void;
}

export function ScreenerPanel({ onSelectTicker }: Props) {
  const [preset, setPreset] = useState("quality_compounders");
  const [rows, setRows] = useState<ScreenerRow[]>([]);
  const [totalCached, setTotalCached] = useState(0);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    fetch(`/api/v1/screener?preset=${encodeURIComponent(preset)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (!cancelled && json) {
          setRows(Array.isArray(json.results) ? json.results : []);
          setTotalCached(Number(json.total_cached || 0));
        }
      })
      .catch(() => {
        if (!cancelled) setRows([]);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [preset]);

  return (
    <div className="panel" style={{ marginTop: "1rem" }}>
      <div className="panel-head" style={{ flexWrap: "wrap", gap: "0.5rem" }}>
        <div>
          <h3 className="panel-title" style={{ margin: 0 }}>
            Fundamentals &amp; Edge Screener (Screener.in-Class)
          </h3>
          <span className="muted" style={{ fontSize: "0.76rem" }}>
            Screening {totalCached} cached stocks · Ranked by Honest Edge Scorecard (0–100)
          </span>
        </div>
        <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
          {PRESET_LABELS.map(([key, label]) => {
            const active = preset === key;
            return (
              <button
                key={key}
                type="button"
                className={active ? "btn btn-primary" : "btn"}
                onClick={() => setPreset(key)}
                style={{ fontSize: "0.74rem", padding: "4px 9px" }}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {loading ? (
        <div className="empty-state">Running screener…</div>
      ) : rows.length === 0 ? (
        <div className="empty-state">No cached stocks match this preset yet.</div>
      ) : (
        <FocusableTableCard
          title="Fundamentals & Edge Screener"
          subtitle={`${rows.length} matching stocks (out of ${totalCached} cached) · Preset: ${preset}`}
        >
        <div className="table-wrap">
          <table className="data-table" aria-label="Fundamentals screener">
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Sector</th>
                <th className="num">Edge</th>
                <th className="num">P/E</th>
                <th className="num">P/B</th>
                <th className="num">ROE %</th>
                <th className="num">D/E</th>
                <th className="num">Margin %</th>
                <th className="num">Rev Gr %</th>
                <th className="num">Beta</th>
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, 25).map((r) => (
                <tr key={r.ticker}>
                  <td
                    style={{ fontWeight: 700, color: "var(--gold)", cursor: "pointer" }}
                    onClick={() => onSelectTicker(r.ticker)}
                  >
                    {r.ticker}
                  </td>
                  <td className="muted">{r.sector || "—"}</td>
                  <td className="num" style={{ fontWeight: 700 }}>
                    {r.edge_scorecard ? `${r.edge_scorecard.edge_score}/100` : "—"}
                  </td>
                  <td className="num">{r.pe_trailing != null ? `${r.pe_trailing.toFixed(1)}x` : "—"}</td>
                  <td className="num">{r.pb_ratio != null ? `${r.pb_ratio.toFixed(2)}x` : "—"}</td>
                  <td className="num">{r.roe_pct != null ? `${r.roe_pct.toFixed(1)}%` : "—"}</td>
                  <td className="num">{r.debt_to_equity != null ? `${r.debt_to_equity.toFixed(0)}%` : "—"}</td>
                  <td className="num">{r.profit_margin_pct != null ? `${r.profit_margin_pct.toFixed(1)}%` : "—"}</td>
                  <td className="num">{r.revenue_growth_pct != null ? `${r.revenue_growth_pct.toFixed(1)}%` : "—"}</td>
                  <td className="num">{r.beta != null ? r.beta.toFixed(2) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        </FocusableTableCard>
      )}
    </div>
  );
}
