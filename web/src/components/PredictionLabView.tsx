import { useCallback, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";

interface Props {
  horizon: string;
  universe?: string;
  selectedTicker?: string;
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

export function PredictionLabView({ horizon, universe, selectedTicker }: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [scopeTicker, setScopeTicker] = useState<string>("");
  const [availableTickers, setAvailableTickers] = useState<string[]>([]);
  const [oofRows, setOofRows] = useState<Array<Record<string, string | number>>>([]);
  const [holdoutRows, setHoldoutRows] = useState<Array<Record<string, string | number>>>([]);
  const [calCurve, setCalCurve] = useState<
    Array<{ bin: string; mean_pred_prob: number; actual_freq: number; count: number }>
  >([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"tearsheet" | "metrics" | "archive">("tearsheet");

  // Daily Prediction Archive & Post-Mortem state
  const [archiveDate, setArchiveDate] = useState<string>("");
  const [archiveTicker, setArchiveTicker] = useState<string>("");
  const [archiveRows, setArchiveRows] = useState<ArchivePrediction[]>([]);
  const [archiveHitRate, setArchiveHitRate] = useState<number | null>(null);
  const [archiveLoading, setArchiveLoading] = useState(false);
  const [savingId, setSavingId] = useState<number | null>(null);
  const [draftNotes, setDraftNotes] = useState<Record<number, string>>({});
  const [draftTags, setDraftTags] = useState<Record<number, string>>({});
  const [tearsheet, setTearsheet] = useState<{
    available: boolean;
    n_rows?: number;
    quantiles?: {
      buckets: Array<{ quantile: string; mean_ret_bps: number; ann_ret_pct: number; hit_rate_pct: number; sharpe: number; count: number }>;
      long_short_spread_bps: number;
      long_short_ann_pct: number;
      monotonic: boolean;
    };
    rolling_ic?: Array<{ date: string; rolling_ic: number }>;
    tail_risk?: { var_95_pct: number; cvar_95_pct: number; cvar_99_pct: number };
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    const qs = new URLSearchParams({ horizon });
    if (scopeTicker) qs.set("ticker", scopeTicker);
    fetch(`/api/v1/research/tearsheet?${qs.toString()}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (!cancelled) {
          setTearsheet(json);
          if (Array.isArray(json?.available_tickers) && json.available_tickers.length > 0) {
            setAvailableTickers(json.available_tickers);
          }
        }
      })
      .catch(() => {
        if (!cancelled) setTearsheet(null);
      });
    return () => {
      cancelled = true;
    };
  }, [horizon, scopeTicker]);

  useEffect(() => {
    setArchiveTicker(scopeTicker);
  }, [scopeTicker]);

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
      <div className="panel" style={{ padding: "0.7rem 1rem" }}>
        <strong>Prediction Lab</strong>{" "}
        <span className="muted" style={{ fontSize: "0.82rem" }}>
          — Validates whether the models actually rank &amp; calibrate out-of-sample (monotonic Q1–Q5 spread, rolling IC, tail risk, and frozen daily post-mortems) before trusting any live signal.
        </span>
      </div>
      <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", alignItems: "center" }}>
          {(
            [
              ["tearsheet", "Signal Tearsheet"],
              ["metrics", "OOF & Holdout"],
              ["archive", `Prediction Archive (${archiveRows.length})`],
            ] as Array<["tearsheet" | "metrics" | "archive", string]>
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={activeTab === key ? "btn btn-primary" : "btn"}
              onClick={() => setActiveTab(key)}
              style={{ fontSize: "0.8rem", padding: "6px 12px" }}
            >
              {label}
            </button>
          ))}
        </div>
        <div style={{ display: "flex", gap: "0.45rem", alignItems: "center", flexWrap: "wrap", fontSize: "0.78rem" }}>
          {universe && <span className="muted mono">Universe: {universe}</span>}
          <select
            value={scopeTicker}
            onChange={(e) => setScopeTicker(e.target.value)}
            aria-label="Filter analytics by stock"
            style={{ fontSize: "0.78rem", padding: "4px 8px" }}
          >
            <option value="">All Stocks ({availableTickers.length || "artifact"})</option>
            {selectedTicker && !availableTickers.includes(selectedTicker) && (
              <option value={selectedTicker}>{selectedTicker}</option>
            )}
            {availableTickers.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && <div className="empty-state">Loading prediction laboratory metrics...</div>}
      {error && <div className="error-banner">{error}</div>}

      {!loading && !error && (
        <>
          {activeTab === "metrics" && renderTable(`Walk-Forward OOF Evaluation (${horizon})`, oofRows)}
          {activeTab === "metrics" && renderTable(`Untouched Final Holdout Evaluation (${horizon})`, holdoutRows)}

          {activeTab === "metrics" && calCurve.length > 0 && (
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
                      formatter={(val: number, name: string) => [`${Number(val).toFixed(2)}%`, name]}
                      cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="mean_pred_prob" name="Predicted Prob %" stroke={pal.accent} strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="actual_freq" name="Actual Up Freq %" stroke={pal.green} strokeWidth={2} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {activeTab === "tearsheet" && tearsheet && !tearsheet.available && (
            <div className="empty-state">
              {`No OOF tearsheet available for ${scopeTicker || horizon}. Try selecting "All Stocks" or another ticker from the dropdown.`}
            </div>
          )}

          {activeTab === "tearsheet" && tearsheet?.available && (
            <div className="panel">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.75rem" }}>
                <div>
                  <h3 style={{ margin: 0 }}>Institutional Signal Tearsheet ({horizon})</h3>
                  <p className="muted" style={{ margin: "0.2rem 0 0" }}>
                    Quantile monotonicity (Q1–Q5), Q5−Q1 long-short spread, rolling 63d Rank IC &amp; empirical tail risk ({tearsheet.n_rows?.toLocaleString()} OOF rows).
                  </p>
                </div>
                <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", fontSize: "0.8rem" }} className="mono">
                  <span>Q5−Q1: <strong>{tearsheet.quantiles?.long_short_spread_bps ?? 0} bps</strong> ({tearsheet.quantiles?.monotonic ? "Monotonic ✓" : "Non-monotonic"})</span>
                  <span>VaR 95%: <strong>{tearsheet.tail_risk?.var_95_pct ?? 0}%</strong></span>
                  <span>CVaR 95%: <strong>{tearsheet.tail_risk?.cvar_95_pct ?? 0}%</strong></span>
                  <span>CVaR 99%: <strong>{tearsheet.tail_risk?.cvar_99_pct ?? 0}%</strong></span>
                </div>
              </div>
              <div className="grid-2">
                {tearsheet.quantiles && tearsheet.quantiles.buckets.length > 0 && (
                  <div>
                    <h4 style={{ margin: "0 0 0.4rem", fontSize: "0.85rem" }}>Mean Forward Return by Quantile (bps)</h4>
                    <div style={{ width: "100%", height: 220 }}>
                      <ResponsiveContainer>
                        <BarChart data={tearsheet.quantiles.buckets}>
                          <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                          <XAxis dataKey="quantile" stroke={pal.tick} />
                          <YAxis stroke={pal.tick} tickFormatter={(v: number) => `${v.toFixed(0)}`} />
                          <ReferenceLine y={0} stroke={pal.axis} />
                          <Tooltip
                            contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                            itemStyle={{ color: pal.tooltipText }}
                            labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                            formatter={(val: number) => [`${Number(val).toFixed(2)} bps`, "Mean Fwd Ret"]}
                          />
                          <Bar dataKey="mean_ret_bps" name="Mean Ret (bps)" radius={[4, 4, 0, 0]}>
                            {tearsheet.quantiles.buckets.map((b) => (
                              <Cell key={b.quantile} fill={b.mean_ret_bps >= 0 ? pal.green : pal.red} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
                {tearsheet.rolling_ic && tearsheet.rolling_ic.length > 0 && (
                  <div>
                    <h4 style={{ margin: "0 0 0.4rem", fontSize: "0.85rem" }}>Rolling 63-Date Cross-Sectional Rank IC</h4>
                    <div style={{ width: "100%", height: 220 }}>
                      <ResponsiveContainer>
                        <LineChart data={tearsheet.rolling_ic}>
                          <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                          <XAxis dataKey="date" stroke={pal.tick} tick={{ fill: pal.tick, fontSize: 10 }} minTickGap={35} />
                          <YAxis stroke={pal.tick} tickFormatter={(v: number) => v.toFixed(2)} />
                          <ReferenceLine y={0} stroke={pal.axis} />
                          <Tooltip
                            contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                            itemStyle={{ color: pal.tooltipText }}
                            labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                            formatter={(val: number) => [Number(val).toFixed(4), "Rolling IC"]}
                          />
                          <Line type="monotone" dataKey="rolling_ic" name="Rolling IC" stroke={pal.accent} strokeWidth={2} dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Daily Prediction Archive & Post-Mortem Review */}
          {activeTab === "archive" && (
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
          )}
        </>
      )}
    </div>
  );
}
