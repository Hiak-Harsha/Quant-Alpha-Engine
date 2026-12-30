import { useCallback, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";

interface Props {
  horizon: string;
}

type FactorRow = {
  feature: string;
  category: string;
  mean_ic: number;
  ic_std: number;
  ic_ir: number;
  positive_ic_pct: number;
  turnover_proxy: number;
  missing_pct: number;
  status: string;
  n_timestamps: number;
};

type DiscoveredRow = {
  name: string;
  formula: string;
  mean_ic: number;
  ic_ir: number;
  sign_consistency_pct: number;
  turnover_proxy: number;
  n_periods: number;
  accepted: boolean | number;
  reason: string;
};

export function AlphaDiscoveryView({ horizon }: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [factors, setFactors] = useState<FactorRow[]>([]);
  const [shapTop, setShapTop] = useState<Array<{ feature: string; mean_abs_shap: number }>>([]);
  const [discovered, setDiscovered] = useState<DiscoveredRow[]>([]);
  const [discUniverse, setDiscUniverse] = useState("india_it_leaders");
  const [discovering, setDiscovering] = useState(false);
  const [discNotice, setDiscNotice] = useState<string | null>(null);
  const [filterCat, setFilterCat] = useState("ALL");
  const [sortBy, setSortBy] = useState<"mean_ic" | "ic_ir" | "positive_ic_pct" | "turnover_proxy">("ic_ir");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const toggleSort = (col: "mean_ic" | "ic_ir" | "positive_ic_pct" | "turnover_proxy") => {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  };
  const sortIcon = (col: string) => (sortBy === col ? (sortDir === "desc" ? " ↓" : " ↑") : "");

  const loadData = useCallback(() => {
    setLoading(true);
    setError(null);
    Promise.all([
      api.getFactorsRegistry(horizon),
      api.getDiscoveredFactors(horizon, 40).catch(() => ({ factors: [] })),
    ])
      .then(([res, discRes]) => {
        setFactors(res.factors ?? []);
        setShapTop(res.shap_top ?? []);
        setDiscovered(discRes.factors ?? []);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [horizon]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleRunDiscovery = async () => {
    setDiscovering(true);
    setDiscNotice(null);
    try {
      const res = await api.runFactorDiscovery(horizon, discUniverse);
      setDiscovered(res.factors ?? []);
      setDiscNotice(`Evaluated ${res.evaluated} causal factors on ${discUniverse} (${res.accepted} accepted, ${res.evaluated - res.accepted} rejected).`);
    } catch (err) {
      setDiscNotice(err instanceof Error ? err.message : "Factor discovery failed");
    } finally {
      setDiscovering(false);
    }
  };

  const categories = ["ALL", ...Array.from(new Set(factors.map((f) => f.category)))];
  const visible = (filterCat === "ALL" ? factors : factors.filter((f) => f.category === filterCat))
    .slice()
    .sort((a, b) => {
      const av = Math.abs(Number(a[sortBy] ?? 0));
      const bv = Math.abs(Number(b[sortBy] ?? 0));
      return sortDir === "desc" ? bv - av : av - bv;
    });

  const badgeClass = (status: string) => {
    if (status === "STRONG_EVIDENCE") return "badge-bull";
    if (status === "MODERATE_EVIDENCE") return "badge-live";
    if (status === "DATA_QUALITY_FAILURE") return "badge-bear";
    return "badge-neut";
  };

  const shapChartData = shapTop.slice(0, 12).map((s) => ({
    feature: s.feature.length > 22 ? `${s.feature.slice(0, 20)}..` : s.feature,
    fullFeature: s.feature,
    value: Number(s.mean_abs_shap.toFixed(5)),
  }));

  return (
    <div className="stack">
      <div className="panel" style={{ padding: "0.7rem 1rem" }}>
        <strong>Alpha Discovery</strong>{" "}
        <span className="muted" style={{ fontSize: "0.82rem" }}>
          — Measures cross-sectional Rank IC, IC IR, and turnover for every causal factor — honestly logging both accepted and rejected ideas.
        </span>
      </div>
      <div className="panel">
        <div className="panel-head">
          <div>
            <h3>Automated Causal Factor Discovery Lab ({horizon})</h3>
            <p className="muted">
              Synthesizes and grades candidate causal interactions by cross-sectional Spearman IC, IC IR, sign stability,
              and lag-1 turnover proxy — honestly logging both accepted and rejected factors.
            </p>
          </div>
          <div className="inline-actions">
            <select aria-label="Discovery Universe" value={discUniverse} onChange={(e) => setDiscUniverse(e.target.value)}>
              <option value="india_it_leaders">india_it_leaders</option>
              <option value="india_bullion_rates">india_bullion_rates</option>
              <option value="india_banking_fin">india_banking_fin</option>
              <option value="india_auto_defense_infra">india_auto_defense_infra</option>
              <option value="india_nifty100_growth">india_nifty100_growth</option>
            </select>
            <button className="btn btn-primary btn-sm" onClick={handleRunDiscovery} disabled={discovering}>
              {discovering ? "Scanning..." : "Run Factor Discovery"}
            </button>
          </div>
        </div>
        {discNotice && <div className="notice-banner" style={{ marginBottom: "0.75rem" }}>{discNotice}</div>}
        {discovered.length === 0 ? (
          <div className="empty-state">
            No discovered factors recorded yet for &ldquo;{horizon}&rdquo;. Click <strong>Run Factor Discovery</strong> to scan candidate alphas.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Factor</th>
                  <th>Formula</th>
                  <th className="num">Mean IC</th>
                  <th className="num">IC IR</th>
                  <th className="num">Sign %</th>
                  <th className="num">Turnover</th>
                  <th>Gate Status</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {discovered.map((d, i) => {
                  const ok = Boolean(d.accepted);
                  return (
                    <tr key={`${d.name}-${i}`}>
                      <td className="mono">{d.name}</td>
                      <td className="mono muted">{d.formula}</td>
                      <td className={`num ${d.mean_ic > 0 ? "up" : d.mean_ic < 0 ? "down" : ""}`}>
                        {d.mean_ic >= 0 ? "+" : ""}
                        {Number(d.mean_ic).toFixed(4)}
                      </td>
                      <td className="num">{Number(d.ic_ir).toFixed(3)}</td>
                      <td className="num">{Number(d.sign_consistency_pct).toFixed(1)}%</td>
                      <td className="num">{Number(d.turnover_proxy).toFixed(3)}</td>
                      <td>
                        <span className={`badge ${ok ? "badge-bull" : "badge-neut"}`}>{ok ? "ACCEPTED" : "REJECTED"}</span>
                      </td>
                      <td className="muted">{d.reason}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {shapChartData.length > 0 && (
        <div className="panel">
          <h3>Top Global SHAP Attribution (Visual Importance)</h3>
          <p className="muted">Mean |SHAP| impact of the top 12 features inside the active LightGBM model (attribution, not causality).</p>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapChartData} layout="vertical" margin={{ top: 4, right: 52, left: 10, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} horizontal={false} />
                <XAxis type="number" tick={{ fill: pal.tick, fontSize: 10 }} tickFormatter={(v: number) => v.toFixed(3)} />
                <YAxis type="category" dataKey="feature" width={165} tick={{ fill: pal.tickStrong, fontSize: 10.5 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                  itemStyle={{ color: pal.tooltipText }}
                  labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                  formatter={(val: number) => [Number(val).toFixed(5), "Mean |SHAP|"]}
                  cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                />
                <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={20}>
                  <LabelList
                    dataKey="value"
                    position="right"
                    formatter={(v: number) => Number(v).toFixed(4)}
                    style={{ fill: pal.tickStrong, fontSize: 9.5, fontFamily: "'JetBrains Mono', monospace" }}
                  />
                  {shapChartData.map((_, idx) => (
                    <Cell key={idx} fill={idx < 3 ? pal.accent : pal.green} fillOpacity={0.92 - idx * 0.035} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="panel">
        <div className="panel-head">
          <div>
            <h3>Alpha Factor Evidence Registry ({horizon})</h3>
            <p className="muted">
              Out-of-fold Spearman Rank IC, Information Ratio (IC IR), sign stability, and turnover proxy. Factors are
              classified by empirical evidence — never by in-sample fit alone.
            </p>
          </div>
          <select value={filterCat} onChange={(e) => setFilterCat(e.target.value)}>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        {loading && <div className="skeleton" style={{ height: "42px" }} />}
        {error && <div className="error-banner">{error}</div>}
        {!loading && !error && visible.length === 0 && (
          <div className="empty-state">
            No factor evidence records available. Train a walk-forward model bundle for &ldquo;{horizon}&rdquo; first.
          </div>
        )}

        {visible.length > 0 && (
          <div className="table-wrap">
            <table className="data-table" aria-label="Alpha Factor Evidence Registry">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Category</th>
                  <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("mean_ic")}>Mean IC{sortIcon("mean_ic")}</th>
                  <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("ic_ir")}>IC IR{sortIcon("ic_ir")}</th>
                  <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("positive_ic_pct")}>Pos IC %{sortIcon("positive_ic_pct")}</th>
                  <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("turnover_proxy")}>Turnover{sortIcon("turnover_proxy")}</th>
                  <th className="num">Bars</th>
                  <th>Evidence Status</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((f) => (
                  <tr key={f.feature}>
                    <td className="mono">{f.feature}</td>
                    <td>{f.category}</td>
                    <td className={`num ${f.mean_ic > 0 ? "up" : f.mean_ic < 0 ? "down" : ""}`}>
                      {f.mean_ic >= 0 ? "+" : ""}
                      {f.mean_ic.toFixed(4)}
                    </td>
                    <td className="num">{f.ic_ir.toFixed(3)}</td>
                    <td className="num">{f.positive_ic_pct.toFixed(1)}%</td>
                    <td className="num">{f.turnover_proxy.toFixed(3)}</td>
                    <td className="num">{f.n_timestamps}</td>
                    <td>
                      <span className={`badge ${badgeClass(f.status)}`}>{f.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
