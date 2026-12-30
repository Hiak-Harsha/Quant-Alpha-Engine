import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Search, TrendingDown, TrendingUp } from "lucide-react";
import { api } from "../api";
import { FocusableTableCard } from "./FocusModal";
import { ScreenerPanel } from "./ScreenerPanel";
import type { ScanResponse } from "../types";

interface Props {
  scan: ScanResponse | null;
  loading: boolean;
  onSelectTicker: (ticker: string) => void;
  onQuickTrade: (ticker: string) => void;
}

function formatExactPrice(v: unknown): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 });
}

function verdictBadge(rawVerdict: string) {
  const v = rawVerdict.toUpperCase();
  if (v.includes("BULLISH")) return "badge badge-bull";
  if (v.includes("BEARISH")) return "badge badge-bear";
  return "badge badge-neut";
}

export function MarketRadar({ scan, loading, onSelectTicker, onQuickTrade }: Props) {
  const [radarTab, setRadarTab] = useState<"radar" | "screener">("radar");
  const [search, setSearch] = useState("");
  const [segment, setSegment] = useState("ALL");
  const [signalFilter, setSignalFilter] = useState("ALL");
  const [sortBy, setSortBy] = useState<"composite_ret_pct" | "prob_up_pct" | "garch_vol_pct" | "alloc_pct" | "ticker">("composite_ret_pct");
  const [sortAsc, setSortAsc] = useState(false);
  const [deriv, setDeriv] = useState<{
    symbol: string;
    available: boolean;
    error?: string;
    underlying_value?: number;
    pcr_oi?: number;
    pcr_volume?: number;
    max_pain_strike?: number;
    atm_iv_skew?: number;
  } | null>(null);
  const [fiiDii, setFiiDii] = useState<{
    available: boolean;
    rows: Array<Record<string, unknown>>;
    error?: string;
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .getIndiaDerivatives("NIFTY")
      .then((res) => {
        if (!cancelled) setDeriv(res);
      })
      .catch(() => {
        if (!cancelled) setDeriv(null);
      });
    api
      .getIndiaFiiDii()
      .then((res) => {
        if (!cancelled) setFiiDii(res);
      })
      .catch(() => {
        if (!cancelled) setFiiDii(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const toggleSort = (col: typeof sortBy) => {
    if (sortBy === col) setSortAsc((p) => !p);
    else {
      setSortBy(col);
      setSortAsc(col === "ticker");
    }
  };

  const segments = useMemo(() => {
    if (!scan) return ["ALL"];
    return ["ALL", ...Array.from(new Set(scan.scan_rows.map((r) => r.market))).sort()];
  }, [scan]);

  const filteredRows = useMemo(() => {
    if (!scan) return [];
    const base = scan.scan_rows.filter((r) => {
      if (segment !== "ALL" && r.market !== segment) return false;
      if (search && !r.ticker.toUpperCase().includes(search.toUpperCase())) return false;
      if (signalFilter === "BULLISH" && !r.raw_verdict.includes("BULLISH")) return false;
      if (signalFilter === "BEARISH" && !r.raw_verdict.includes("BEARISH")) return false;
      if (signalFilter === "GATED_PASS" && !r.gate_passed) return false;
      return true;
    });
    return [...base].sort((a, b) => {
      if (sortBy === "ticker") {
        return sortAsc ? a.ticker.localeCompare(b.ticker) : b.ticker.localeCompare(a.ticker);
      }
      const av = Number(a[sortBy] ?? 0);
      const bv = Number(b[sortBy] ?? 0);
      return sortAsc ? av - bv : bv - av;
    });
  }, [scan, segment, search, signalFilter, sortBy, sortAsc]);

  if (loading && !scan) {
    return <div className="panel">Loading market radar &amp; closed-bar forecasts...</div>;
  }
  if (!scan) {
    return <div className="panel">No scan data available for this selection.</div>;
  }

  const { gate_info, pulse, gainers, decliners, metals, scan_rows } = scan;
  const rawBull = scan_rows.filter((r) => r.raw_verdict.includes("BULLISH")).length;
  const rawBear = scan_rows.filter((r) => r.raw_verdict.includes("BEARISH")).length;
  const grossAlloc = scan_rows.reduce((acc, r) => acc + Math.abs(r.alloc_pct || 0), 0);

  return (
    <div>
      <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", alignItems: "center", marginBottom: "0.85rem" }}>
        <button
          type="button"
          className={radarTab === "radar" ? "btn btn-primary" : "btn"}
          onClick={() => setRadarTab("radar")}
          style={{ fontSize: "0.8rem", padding: "6px 12px" }}
        >
          Radar &amp; Signals
        </button>
        <button
          type="button"
          className={radarTab === "screener" ? "btn btn-primary" : "btn"}
          onClick={() => setRadarTab("screener")}
          style={{ fontSize: "0.8rem", padding: "6px 12px" }}
        >
          Fundamentals Screener
        </button>
      </div>

      {radarTab === "screener" ? (
        <ScreenerPanel onSelectTicker={onSelectTicker} />
      ) : (
      <>
      {/* Live NSE Derivatives & FII/DII Institutional Flow */}
      {(deriv || fiiDii) && (
        <div className="panel" style={{ marginBottom: "1rem" }}>
          <div className="panel-head">
            <h3 className="panel-title">NSE Derivatives &amp; FII/DII Institutional Flows</h3>
            <span className={`badge ${deriv?.available || fiiDii?.available ? "badge-pos" : "badge-neut"}`}>
              {deriv?.available || fiiDii?.available ? "NSE LIVE" : "STANDBY / RATE-LIMITED"}
            </span>
          </div>
          <div className="kpi-grid">
            <div className="metric-card">
              <div className="metric-label">NIFTY PCR (OI / Vol)</div>
              <div className="metric-value num">
                {deriv?.available ? `${Number(deriv.pcr_oi || 0).toFixed(2)} / ${Number(deriv.pcr_volume || 0).toFixed(2)}` : "—"}
              </div>
              <div className="metric-sub muted">
                {deriv?.available ? `Underlying: ${Number(deriv.underlying_value || 0).toLocaleString()}` : deriv?.error || "Using causal VIX/FX proxies"}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Max Pain / ATM IV Skew</div>
              <div className="metric-value num">
                {deriv?.available ? `${Number(deriv.max_pain_strike || 0).toLocaleString()} | ${Number(deriv.atm_iv_skew || 0).toFixed(2)}` : "—"}
              </div>
              <div className="metric-sub muted">Options positioning gauge</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">FII / DII Cash Flow Rows</div>
              <div className="metric-value num">
                {fiiDii?.available ? fiiDii.rows.length : 0}
              </div>
              <div className="metric-sub muted">
                {fiiDii?.available && fiiDii.rows.length > 0
                  ? `${String(fiiDii.rows[0].category || "FII/DII")}: ${String(fiiDii.rows[0].netValue || "—")}`
                  : fiiDii?.error || "Using causal USD/INR flow proxy"}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Market & Precious Metals Pulse Strip */}
      <div className="pulse-grid">
        {pulse.map((p) => (
          <div className="metric-card" key={p.ticker}>
            <div className="metric-label">{p.ticker}</div>
            <div className="metric-value num">{p.formatted}</div>
            <div className={`metric-sub num ${p.chg_pct >= 0 ? "up" : "dn"}`}>
              {p.chg_pct >= 0 ? "+" : ""}
              {p.chg_pct.toFixed(2)}%
            </div>
          </div>
        ))}
      </div>

      {/* Research / PassGate Status Banner */}
      <div className={gate_info.passed ? "banner-ok" : "banner-warn"}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontWeight: 700, marginBottom: "0.25rem" }}>
          {gate_info.passed ? <CheckCircle2 size={18} color="var(--green)" /> : <AlertTriangle size={18} color="var(--amber)" />}
          <span>{gate_info.headline}</span>
        </div>
        <div style={{ fontSize: "0.84rem", color: "var(--text)" }}>
          {gate_info.detail}.{" "}
          {!gate_info.passed &&
            "Click any row below to inspect full WHY justification or log into the Paper Trading Simulator."}
        </div>
      </div>

      {/* Summary KPIs */}
      <div className="kpi-grid">
        <div className="metric-card">
          <div className="metric-label">Assets Scanned</div>
          <div className="metric-value num">{scan_rows.length}</div>
          <div className="metric-sub muted">Skipped (short history): {scan.skipped_count}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Raw Bullish / Bearish</div>
          <div className="metric-value num">
            <span className="up">{rawBull}</span> / <span className="dn">{rawBear}</span>
          </div>
          <div className="metric-sub muted">Ungated closed-bar signals</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Live Portfolio Alloc</div>
          <div className="metric-value num">{grossAlloc.toFixed(1)}%</div>
          <div className="metric-sub warn">{gate_info.passed ? "Portfolio Constrained <= 100%" : "Locked 0% by PassGate"}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">OOS Benchmark Alpha</div>
          <div className={`metric-value num ${gate_info.alpha_ann_pct > 0 ? "up" : "dn"}`}>
            {gate_info.alpha_ann_pct >= 0 ? "+" : ""}
            {gate_info.alpha_ann_pct.toFixed(2)}%/yr
          </div>
          <div className="metric-sub muted">HAC t = {gate_info.hac_t_stat.toFixed(2)} | DSR = {gate_info.dsr_prob.toFixed(3)}</div>
        </div>
      </div>

      {/* Side-by-Side Potential Profit vs Potential Loss Watchlists */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
              <TrendingUp size={17} color="var(--green)" /> Potential Profit Candidates (Raw Upside)
            </h3>
            <span className="badge badge-bull">Click stock for WHY</span>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>Ref Date</th>
                  <th>Last Close</th>
                  <th>Model View</th>
                  <th>Est. Move</th>
                  <th>Pred. Close</th>
                  <th>Up Prob</th>
                  <th>Agree</th>
                </tr>
              </thead>
              <tbody>
                {gainers.map((r) => (
                  <tr className="clickable" key={r.Ticker} onClick={() => onSelectTicker(r.Ticker)}>
                    <td style={{ fontWeight: 700, color: "var(--text-strong)" }}>{r.Ticker}</td>
                    <td className="num muted">{r["Bar Date"]}</td>
                    <td className="num">{formatExactPrice(r["Last Close"])}</td>
                    <td>
                      <span className={verdictBadge(r["Model View"])}>{r["Model View"]}</span>
                    </td>
                    <td className="num up" style={{ fontWeight: 700 }}>
                      +{Number(r["Est. Move %"]).toFixed(2)}%
                    </td>
                    <td className="num up" style={{ fontWeight: 700 }}>
                      {formatExactPrice(r["Est. Target"] ?? r["Last Close"])}
                    </td>
                    <td className="num">{Number(r["Up Prob %"]).toFixed(1)}%</td>
                    <td className="num">{Number(r["Model Agree %"]).toFixed(0)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
              <TrendingDown size={17} color="var(--red)" /> Potential Loss / Risk Candidates
            </h3>
            <span className="badge badge-gate">Cash Long-Only Guard</span>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>Ref Date</th>
                  <th>Last Close</th>
                  <th>Est. Move</th>
                  <th>Pred. Close</th>
                  <th>1-Sigma Band</th>
                  <th>Up Prob</th>
                  <th>Execution Rule</th>
                </tr>
              </thead>
              <tbody>
                {decliners.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="muted">
                      No negative expected-return assets on this closed-bar scan.
                    </td>
                  </tr>
                ) : (
                  decliners.map((r) => (
                    <tr className="clickable" key={r.Ticker} onClick={() => onSelectTicker(r.Ticker)}>
                      <td style={{ fontWeight: 700, color: "var(--text-strong)" }}>{r.Ticker}</td>
                      <td className="num muted">{r["Bar Date"]}</td>
                      <td className="num">{formatExactPrice(r["Last Close"])}</td>
                      <td className="num dn" style={{ fontWeight: 700 }}>
                        {Number(r["Est. Move %"]).toFixed(2)}%
                      </td>
                      <td className="num dn" style={{ fontWeight: 700 }}>
                        {formatExactPrice(r["Est. Target"] ?? r["Last Close"])}
                      </td>
                      <td className="num muted">{r["Expected Range"]}</td>
                      <td className="num">{Number(r["Up Prob %"]).toFixed(1)}%</td>
                      <td style={{ fontSize: "0.76rem", color: "var(--amber)" }}>{r["Execution Note"]}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Gold & Silver ETFs + Bullion Spotlight */}
      {metals.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title">Gold &amp; Silver ETFs + Global Bullion Spotlight</h3>
            <span className="muted" style={{ fontSize: "0.78rem" }}>
              Cluster exposure capped at 25% when live
            </span>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>Ref Date</th>
                  <th>Last Close</th>
                  <th>1-Bar Chg</th>
                  <th>Model View</th>
                  <th>Est. Move</th>
                  <th>Pred. Close</th>
                  <th>1-Sigma Price Band</th>
                  <th>Up Prob</th>
                  <th>Ann Vol</th>
                  <th>Gate / Note</th>
                </tr>
              </thead>
              <tbody>
                {metals.map((m) => (
                  <tr className="clickable" key={m.Ticker} onClick={() => onSelectTicker(m.Ticker)}>
                    <td style={{ fontWeight: 700 }}>{m.Ticker}</td>
                    <td className="num muted">{m["Bar Date"]}</td>
                    <td className="num">{formatExactPrice(m["Last Close"])}</td>
                    <td className={`num ${m["1-Bar Chg %"] >= 0 ? "up" : "dn"}`}>
                      {m["1-Bar Chg %"] >= 0 ? "+" : ""}
                      {Number(m["1-Bar Chg %"]).toFixed(2)}%
                    </td>
                    <td>
                      <span className={verdictBadge(m["Model View"])}>{m["Model View"]}</span>
                    </td>
                    <td className={`num ${m["Est. Move %"] >= 0 ? "up" : "dn"}`}>
                      {m["Est. Move %"] >= 0 ? "+" : ""}
                      {Number(m["Est. Move %"]).toFixed(2)}%
                    </td>
                    <td className={`num ${m["Est. Move %"] >= 0 ? "up" : "dn"}`} style={{ fontWeight: 700 }}>
                      {formatExactPrice(m["Est. Target"] ?? m["Last Close"])}
                    </td>
                    <td className="num muted">{m["Pred. Range Price"] || m["Expected Range"]}</td>
                    <td className="num">{Number(m["Up Prob %"]).toFixed(1)}%</td>
                    <td className="num">{Number(m["Ann Vol %"]).toFixed(1)}%</td>
                    <td style={{ fontSize: "0.76rem", color: "var(--amber)" }}>{m["Execution Note"]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Full Interactive Universe Screener */}
      <div className="panel">
        <div className="panel-head">
          <h3 className="panel-title">Full Interactive Market Screener ({filteredRows.length} Assets)</h3>
          <div className="controls">
            <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
              <Search size={14} style={{ position: "absolute", left: "9px", color: "var(--muted)" }} />
              <input
                style={{ paddingLeft: "1.8rem", width: "170px" }}
                placeholder="Search symbol..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <select value={segment} onChange={(e) => setSegment(e.target.value)}>
              {segments.map((s) => (
                <option key={s} value={s}>
                  {s === "ALL" ? "All Segments" : s}
                </option>
              ))}
            </select>
            <select value={signalFilter} onChange={(e) => setSignalFilter(e.target.value)}>
              <option value="ALL">All Signals</option>
              <option value="BULLISH">Raw Bullish Only</option>
              <option value="BEARISH">Raw Bearish Only</option>
              <option value="GATED_PASS">Edge-Gate Passed</option>
            </select>
          </div>
        </div>
        <FocusableTableCard title="Live Market Signals" subtitle={`${filteredRows.length} filtered tickers`}>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th className="clickable" onClick={() => toggleSort("ticker")}>Ticker {sortBy === "ticker" ? (sortAsc ? "▲" : "▼") : ""}</th>
                <th>Segment</th>
                <th>Bar Date</th>
                <th>Close</th>
                <th>1-Bar %</th>
                <th>Model View</th>
                <th className="clickable" onClick={() => toggleSort("composite_ret_pct")}>Est. Move {sortBy === "composite_ret_pct" ? (sortAsc ? "▲" : "▼") : ""}</th>
                <th>Pred. Close</th>
                <th className="clickable" onClick={() => toggleSort("prob_up_pct")}>Up Prob {sortBy === "prob_up_pct" ? (sortAsc ? "▲" : "▼") : ""}</th>
                <th>Agree</th>
                <th>GARCH Vol</th>
                <th>Regime</th>
                <th>Live Alloc</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((r) => (
                <tr key={r.ticker}>
                  <td
                    style={{ fontWeight: 700, color: "var(--gold)", cursor: "pointer" }}
                    onClick={() => onSelectTicker(r.ticker)}
                  >
                    {r.ticker}
                  </td>
                  <td className="muted">{r.market}</td>
                  <td className="num muted">{r.as_of}</td>
                  <td className="num">{formatExactPrice(r.close)}</td>
                  <td className={`num ${r.chg_1_pct >= 0 ? "up" : "dn"}`}>
                    {r.chg_1_pct >= 0 ? "+" : ""}
                    {r.chg_1_pct.toFixed(2)}%
                  </td>
                  <td>
                    <span className={verdictBadge(r.raw_verdict)}>{r.raw_verdict}</span>
                  </td>
                  <td className={`num ${r.composite_ret_pct >= 0 ? "up" : "dn"}`}>
                    {r.composite_ret_pct >= 0 ? "+" : ""}
                    {r.composite_ret_pct.toFixed(2)}%
                  </td>
                  <td className={`num ${r.composite_ret_pct >= 0 ? "up" : "dn"}`} style={{ fontWeight: 700 }}>
                    {formatExactPrice(r.close * (1 + r.composite_ret_pct / 100))}
                  </td>
                  <td className="num">{r.prob_up_pct.toFixed(1)}%</td>
                  <td className="num">{r.consensus_pct.toFixed(0)}%</td>
                  <td className="num">{r.garch_vol_pct.toFixed(1)}%</td>
                  <td style={{ fontSize: "0.76rem" }}>{r.regime}</td>
                  <td className="num">{r.alloc_pct.toFixed(1)}%</td>
                  <td>
                    <div style={{ display: "flex", gap: "0.35rem" }}>
                      <button className="btn" onClick={() => onSelectTicker(r.ticker)}>
                        Why
                      </button>
                      <button className="btn btn-primary" onClick={() => onQuickTrade(r.ticker)}>
                        Paper Trade
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        </FocusableTableCard>
      </div>
      </>
      )}
    </div>
  );
}
