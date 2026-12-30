import { useCallback, useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";

interface Props {
  horizon: string;
}

interface ArchivePrediction {
  id: number;
  ticker: string;
  horizon_name: string;
  as_of_timestamp: string;
  entry_price: number;
  verdict: string;
  composite_expected_ret_pct: number;
  prob_up_pct: number;
  actual_asset_ret_pct: number | null;
  direction_correct: number | null;
  news_sentiment: number;
  regime_label: string;
  status: string;
  top_drivers?: Array<{ feature: string; shap?: number; impact?: number }>;
  review_note?: string | null;
  error_tag?: string | null;
}

const ERROR_TAGS = [
  "",
  "earnings_surprise",
  "geopolitical_shock",
  "false_breakout",
  "regime_lag",
  "macro_reversal",
  "liquidity_gap",
  "clean_hit",
];

export function PredictionLabView({ horizon }: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [oofRows, setOofRows] = useState<Array<Record<string, string | number>>>([]);
  const [holdoutRows, setHoldoutRows] = useState<Array<Record<string, string | number>>>([]);
  const [calCurve, setCalCurve] = useState<
    Array<{ bin: string; mean_pred_prob: number; actual_freq: number; count: number }>
  >([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Daily Prediction Archive & Post-Mortem state
  const [archiveDate, setArchiveDate] = useState<string>("");
  const [archiveTicker, setArchiveTicker] = useState<string>("");
  const [archiveRows, setArchiveRows] = useState<ArchivePrediction[]>([]);
  const [archiveHitRate, setArchiveHitRate] = useState<number | null>(null);
  const [archiveLoading, setArchiveLoading] = useState(false);
  const [savingId, setSavingId] = useState<number | null>(null);
  const [draftNotes, setDraftNotes] = useState<Record<number, string>>({});
  const [draftTags, setDraftTags] = useState<Record<number, string>>({});

  useEffect(() => {
    setLoading(true);
    setError(null);
    api
      .getPredictionsLab(horizon)
      .then((res) => {
        setOofRows(res.oof_metrics ?? []);
        setHoldoutRows(res.holdout_metrics ?? []);
        setCalCurve(res.calibration_curve ?? []);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [horizon]);

  const loadArchive = useCallback(async () => {
    setArchiveLoading(true);
    try {
      const qs = new URLSearchParams({ horizon, limit: "100" });
      if (archiveDate.trim()) qs.set("as_of_date", archiveDate.trim());
      if (archiveTicker.trim()) qs.set("ticker", archiveTicker.trim().toUpperCase());
      const res = await fetch(`/api/v1/predictions/archive?${qs.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      setArchiveRows(Array.isArray(json.predictions) ? json.predictions : []);
      setArchiveHitRate(typeof json.hit_rate_pct === "number" ? json.hit_rate_pct : null);
    } catch {
      setArchiveRows([]);
      setArchiveHitRate(null);
    } finally {
      setArchiveLoading(false);
    }
  }, [horizon, archiveDate, archiveTicker]);

  useEffect(() => {
    loadArchive();
  }, [loadArchive]);

  const saveReview = async (row: ArchivePrediction) => {
    setSavingId(row.id);
    try {
      const qs = new URLSearchParams();
      qs.set("review_note", draftNotes[row.id] ?? row.review_note ?? "");
      qs.set("error_tag", draftTags[row.id] ?? row.error_tag ?? "");
      const res = await fetch(`/api/v1/predictions/archive/${row.id}/note?${qs.toString()}`, { method: "POST" });
      if (res.ok) await loadArchive();
    } finally {
      setSavingId(null);
    }
  };

  const renderTable = (title: string, rows: Array<Record<string, string | number>>) => (
    <div className="panel">
      <h3>{title}</h3>
      {rows.length === 0 ? (
        <div className="empty-state">No evaluation rows available for this split.</div>
      ) : (
        <div className="table-wrap">
          <table className="data-table" aria-label={title}>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">MAE %</th>
                <th className="num">RMSE %</th>
                <th className="num">Rank IC</th>
                <th className="num">Hit %</th>
                <th className="num">Hit Edge %</th>
                <th className="num">ROC-AUC</th>
                <th className="num">Brier</th>
                <th className="num">LogLoss</th>
                <th className="num">ECE</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={String(r.model)}>
                  <td className="mono">{String(r.model)}</td>
                  <td className="num">{Number(r.mae_pct).toFixed(3)}</td>
                  <td className="num">{Number(r.rmse_pct).toFixed(3)}</td>
                  <td className={`num ${Number(r.spearman_ic) > 0 ? "up" : "down"}`}>
                    {Number(r.spearman_ic).toFixed(4)}
                  </td>
                  <td className="num">{Number(r.hit_rate_pct).toFixed(2)}%</td>
                  <td className={`num ${Number(r.hit_edge_pct) > 0 ? "up" : "down"}`}>
                    {Number(r.hit_edge_pct) >= 0 ? "+" : ""}
                    {Number(r.hit_edge_pct).toFixed(2)}%
                  </td>
                  <td className="num">{Number(r.roc_auc).toFixed(4)}</td>
                  <td className="num">{Number(r.brier).toFixed(4)}</td>
                  <td className="num">{Number(r.log_loss).toFixed(4)}</td>
                  <td className="num">{Number(r.ece).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );

  return (
    <div className="stack">
      {loading && <div className="empty-state">Loading prediction laboratory metrics...</div>}
      {error && <div className="error-banner">{error}</div>}

      {!loading && !error && (
        <>
          {renderTable(`Walk-Forward OOF Evaluation (${horizon})`, oofRows)}
          {renderTable(`Untouched Final Holdout Evaluation (${horizon})`, holdoutRows)}

          {calCurve.length > 0 && (
            <div className="panel">
              <h3>Probability Calibration Reliability Curve (Meta-Ensemble OOF)</h3>
              <p className="muted">
                Compares predicted P(Up) against actual empirical up-bar frequency across 10 probability bins.
              </p>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  <LineChart data={calCurve}>
                    <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                    <XAxis dataKey="bin" stroke={pal.tick} />
                    <YAxis stroke={pal.tick} domain={[0, 100]} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                      itemStyle={{ color: pal.tooltipText }}
                      labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                      cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="mean_pred_prob" name="Predicted Prob %" stroke={pal.accent} strokeWidth={2} />
                    <Line type="monotone" dataKey="actual_freq" name="Actual Up Freq %" stroke={pal.green} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Daily Prediction Archive & Post-Mortem Review */}
          <div className="panel">
            <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", marginBottom: "0.75rem" }}>
              <div>
                <h3 style={{ margin: 0 }}>Daily Prediction Archive &amp; Post-Mortem ({horizon})</h3>
                <p className="muted" style={{ margin: "0.2rem 0 0" }}>
                  Inspect past frozen predictions objectively (predicted vs. realized) and subjectively (SHAP drivers, sentiment &amp; tags).
                  {archiveHitRate !== null && ` Matured Hit Rate: ${archiveHitRate.toFixed(2)}%`}
                </p>
              </div>
              <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", alignItems: "center" }}>
                <input
                  type="date"
                  value={archiveDate}
                  onChange={(e) => setArchiveDate(e.target.value)}
                  aria-label="Filter by prediction date"
                />
                <input
                  type="text"
                  placeholder="Ticker (e.g. INFY.NS)"
                  value={archiveTicker}
                  onChange={(e) => setArchiveTicker(e.target.value)}
                  style={{ width: "160px" }}
                />
                <button type="button" onClick={loadArchive} disabled={archiveLoading}>
                  {archiveLoading ? "Loading…" : "Filter"}
                </button>
              </div>
            </div>

            {archiveRows.length === 0 ? (
              <div className="empty-state">
                No archived predictions match this filter yet. Daily predictions auto-freeze at 16:15 IST via <code>daily_refresh.py</code>.
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data-table" aria-label="Prediction archive">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Ticker</th>
                      <th>Verdict</th>
                      <th className="num">Pred %</th>
                      <th className="num">Actual %</th>
                      <th>Status</th>
                      <th className="num">Sent</th>
                      <th>Top Driver</th>
                      <th>Error Tag &amp; Note</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {archiveRows.map((row) => {
                      const topDrv = row.top_drivers?.[0]?.feature ?? "—";
                      const tagVal = draftTags[row.id] ?? row.error_tag ?? "";
                      const noteVal = draftNotes[row.id] ?? row.review_note ?? "";
                      return (
                        <tr key={row.id}>
                          <td className="mono">{String(row.as_of_timestamp).slice(0, 10)}</td>
                          <td className="mono">{row.ticker}</td>
                          <td>{row.verdict}</td>
                          <td className={`num ${row.composite_expected_ret_pct >= 0 ? "up" : "down"}`}>
                            {row.composite_expected_ret_pct >= 0 ? "+" : ""}
                            {Number(row.composite_expected_ret_pct).toFixed(2)}%
                          </td>
                          <td className="num">
                            {row.actual_asset_ret_pct !== null && row.actual_asset_ret_pct !== undefined
                              ? `${row.actual_asset_ret_pct >= 0 ? "+" : ""}${Number(row.actual_asset_ret_pct).toFixed(2)}%`
                              : "OPEN"}
                          </td>
                          <td>
                            {row.status === "EVALUATED"
                              ? row.direction_correct === 1
                                ? "HIT"
                                : "MISS"
                              : row.status}
                          </td>
                          <td className="num">{Number(row.news_sentiment ?? 0).toFixed(2)}</td>
                          <td className="mono" style={{ fontSize: "0.75rem" }}>{topDrv}</td>
                          <td>
                            <div style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap" }}>
                              <select
                                value={tagVal}
                                onChange={(e) => setDraftTags((prev) => ({ ...prev, [row.id]: e.target.value }))}
                                style={{ fontSize: "0.75rem" }}
                              >
                                {ERROR_TAGS.map((t) => (
                                  <option key={t} value={t}>
                                    {t || "No tag"}
                                  </option>
                                ))}
                              </select>
                              <input
                                type="text"
                                placeholder="Post-mortem note…"
                                value={noteVal}
                                onChange={(e) => setDraftNotes((prev) => ({ ...prev, [row.id]: e.target.value }))}
                                style={{ width: "150px", fontSize: "0.75rem" }}
                              />
                            </div>
                          </td>
                          <td>
                            <button
                              type="button"
                              onClick={() => saveReview(row)}
                              disabled={savingId === row.id}
                              style={{ fontSize: "0.75rem" }}
                            >
                              {savingId === row.id ? "…" : "Save"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
