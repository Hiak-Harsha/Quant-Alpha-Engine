import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";
import { FocusableTableCard } from "./FocusModal";
import type { BacktestResponse } from "../types";

interface Props {
  horizon: string;
}

export function BacktestView({ horizon }: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [data, setData] = useState<BacktestResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<string>("sharpe");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  };

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setData(null);
    api
      .getBacktest(horizon)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [horizon]);

  if (loading && !data) {
    return (
      <div className="panel" aria-busy="true" aria-label="Loading backtest leaderboard">
        <div className="skeleton" style={{ height: "24px", width: "45%", marginBottom: "0.75rem" }} />
        <div className="skeleton" style={{ height: "160px" }} />
      </div>
    );
  }
  if (error) return <div className="error-banner">{error}</div>;
  if (!data || data.leaderboard.length === 0) {
    return <div className="empty-state">No out-of-sample walk-forward results found for &ldquo;{horizon}&rdquo;.</div>;
  }

  const sortedLeaderboard = [...data.leaderboard].sort((a, b) => {
    const av = Number((a as Record<string, unknown>)[sortBy] ?? 0);
    const bv = Number((b as Record<string, unknown>)[sortBy] ?? 0);
    return sortDir === "desc" ? bv - av : av - bv;
  });
  const sortIcon = (col: string) => (sortBy === col ? (sortDir === "desc" ? " ↓" : " ↑") : "");

  const eqKeys =
    data.equity_curves.length > 0
      ? Object.keys(data.equity_curves[0]).filter((k) => k !== "date" && k !== "Timestamp")
      : [];

  return (
    <div>
      <div className="panel" style={{ padding: "0.7rem 1rem", marginBottom: "1rem" }}>
        <strong>Strategy &amp; Backtest</strong>{" "}
        <span className="muted" style={{ fontSize: "0.82rem" }}>
          — Compares out-of-sample equity curves, drawdowns, and post-cost alpha across all 9 models against Buy &amp; Hold with strict PassGate grading.
        </span>
      </div>
      <div className="panel">
        <div className="panel-head">
          <h3 className="panel-title">Out-of-Sample Walk-Forward Leaderboard — {data.display_name}</h3>
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
            <span className="muted" style={{ fontSize: "0.78rem" }}>
              Benchmarked vs. Equal-Weight &amp; Vol-Matched Buy &amp; Hold
            </span>
            <a
              className="btn"
              href={`/api/v1/backtest/export?horizon=${encodeURIComponent(horizon)}`}
              download
            >
              Export CSV Tearsheet
            </a>
          </div>
        </div>
        <FocusableTableCard title={`Walk-Forward Leaderboard — ${data.display_name}`} subtitle={`${sortedLeaderboard.length} strategies net of statutory costs`}>
        <div className="table-scroll">
          <table aria-label="Strategy Backtest Leaderboard">
            <thead>
              <tr>
                <th>Strategy</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("spearman_ic")}>IC{sortIcon("spearman_ic")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("hit_rate_pct")}>Hit %{sortIcon("hit_rate_pct")}</th>
                <th>Long Base %</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("total_return_pct")}>Return %{sortIcon("total_return_pct")}</th>
                <th>Vol %</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("sharpe")}>Sharpe{sortIcon("sharpe")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("alpha_ann_pct")}>Alpha %/yr{sortIcon("alpha_ann_pct")}</th>
                <th>Beta</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("hac_t_stat")}>HAC t{sortIcon("hac_t_stat")}</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("dsr_prob")}>DSR{sortIcon("dsr_prob")}</th>
                <th>ECE</th>
                <th style={{ cursor: "pointer" }} onClick={() => toggleSort("max_drawdown_pct")}>Max DD %{sortIcon("max_drawdown_pct")}</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              {sortedLeaderboard.map((row) => (
                <tr key={String(row.strategy)}>
                  <td style={{ fontWeight: 700 }}>{row.strategy}</td>
                  <td className="num">{Number(row.spearman_ic ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(row.hit_rate_pct ?? 0).toFixed(2)}%</td>
                  <td className="num muted">{Number(row.always_long_hit_pct ?? 0).toFixed(2)}%</td>
                  <td className={`num ${Number(row.total_return_pct ?? 0) >= 0 ? "up" : "dn"}`}>
                    {Number(row.total_return_pct ?? 0).toFixed(2)}%
                  </td>
                  <td className="num">{Number(row.ann_vol_pct ?? 0).toFixed(2)}%</td>
                  <td className="num" style={{ fontWeight: 700 }}>{Number(row.sharpe ?? 0).toFixed(3)}</td>
                  <td className={`num ${Number(row.alpha_ann_pct ?? 0) > 0 ? "up" : "dn"}`}>
                    {Number(row.alpha_ann_pct ?? 0) >= 0 ? "+" : ""}
                    {Number(row.alpha_ann_pct ?? 0).toFixed(2)}%
                  </td>
                  <td className="num">{Number(row.beta_to_bh ?? 0).toFixed(3)}</td>
                  <td className="num">{Number(row.hac_t_stat ?? 0).toFixed(2)}</td>
                  <td className="num">{Number(row.dsr_prob ?? 0).toFixed(3)}</td>
                  <td className="num">{Number(row.ece ?? 0).toFixed(4)}</td>
                  <td className="num dn">{Number(row.max_drawdown_pct ?? 0).toFixed(2)}%</td>
                  <td>
                    <span className={`badge ${row.gate_passed ? "badge-live" : "badge-gate"}`}>
                      {String(row.edge_verdict)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        </FocusableTableCard>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title">OOS Cumulative Equity Curves (Net of Costs)</h3>
          </div>
          <div style={{ width: "100%", height: "340px" }}>
            <ResponsiveContainer>
              <LineChart data={data.equity_curves} margin={{ top: 8, right: 14, left: 4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                <XAxis dataKey="date" tick={{ fill: pal.tick, fontSize: 11 }} minTickGap={30} />
                <YAxis domain={["auto", "auto"]} tickFormatter={(v: number) => `${v.toFixed(2)}x`} tick={{ fill: pal.tick, fontSize: 11 }} />
                <ReferenceLine y={1} stroke={pal.axis} strokeDasharray="3 3" />
                <Tooltip
                  contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                  itemStyle={{ color: pal.tooltipText }}
                  labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                  formatter={(v: number) => [`${Number(v).toFixed(3)}x`, ""]}
                  cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {eqKeys.slice(0, 6).map((k, idx) => (
                  <Line key={k} type="monotone" dataKey={k} stroke={pal.series[idx % pal.series.length]} dot={false} strokeWidth={2} />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title">Top 15 Global Feature Importance (Mean |SHAP|)</h3>
          </div>
          <div style={{ width: "100%", height: "340px" }}>
            <ResponsiveContainer>
              <BarChart data={[...data.global_shap].reverse()} layout="vertical" margin={{ top: 8, right: 52, left: 10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} horizontal={false} />
                <XAxis type="number" tick={{ fill: pal.tick, fontSize: 10 }} tickFormatter={(v: number) => v.toFixed(3)} />
                <YAxis type="category" dataKey="label" width={185} tick={{ fill: pal.tickStrong, fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                  itemStyle={{ color: pal.tooltipText }}
                  labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                  formatter={(val: number) => [Number(val).toFixed(5), "Mean |SHAP|"]}
                  cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                />
                <Bar dataKey="mean_abs_shap" fill={pal.accent} name="Mean |SHAP|" radius={[0, 4, 4, 0]} maxBarSize={18}>
                  <LabelList
                    dataKey="mean_abs_shap"
                    position="right"
                    formatter={(v: number) => Number(v).toFixed(4)}
                    style={{ fill: pal.tickStrong, fontSize: 9.5, fontFamily: "'JetBrains Mono', monospace" }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <h3 className="panel-title">Per-Asset Ensemble Out-of-Sample Summary</h3>
        </div>
        <FocusableTableCard title="Per-Asset Out-of-Sample Summary" subtitle={`${data.per_asset.length} assets`}>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>OOF Bars</th>
                <th>IC</th>
                <th>Hit %</th>
                <th>Base Long %</th>
                <th>Hit Edge</th>
                <th>Strat Ret %</th>
                <th>B&amp;H Ret %</th>
                <th>Sharpe</th>
                <th>Max DD %</th>
              </tr>
            </thead>
            <tbody>
              {data.per_asset.map((a) => (
                <tr key={String(a.ticker)}>
                  <td style={{ fontWeight: 700 }}>{a.ticker}</td>
                  <td className="num">{a.oof_bars}</td>
                  <td className="num">{Number(a.ensemble_ic ?? 0).toFixed(4)}</td>
                  <td className="num">{Number(a.hit_rate_pct ?? 0).toFixed(1)}%</td>
                  <td className="num muted">{Number(a.always_long_hit_pct ?? 0).toFixed(1)}%</td>
                  <td className={`num ${Number(a.hit_edge_pct ?? 0) >= 0 ? "up" : "dn"}`}>
                    {Number(a.hit_edge_pct ?? 0) >= 0 ? "+" : ""}
                    {Number(a.hit_edge_pct ?? 0).toFixed(2)}%
                  </td>
                  <td className={`num ${Number(a.strategy_ret_pct ?? 0) >= 0 ? "up" : "dn"}`}>
                    {Number(a.strategy_ret_pct ?? 0).toFixed(2)}%
                  </td>
                  <td className="num muted">{Number(a.buy_hold_ret_pct ?? 0).toFixed(2)}%</td>
                  <td className="num">{Number(a.sharpe ?? 0).toFixed(3)}</td>
                  <td className="num dn">{Number(a.max_dd_pct ?? 0).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        </FocusableTableCard>
      </div>
    </div>
  );
}
