import { useEffect, useState } from "react";
import { ArrowRight, Calculator, HelpCircle } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";
import { CandlestickChart, type ChartMarker } from "./CandlestickChart";
import type { AssetDetailResponse } from "../types";

interface Props {
  ticker: string;
  universe: string;
  horizon: string;
  availableTickers: string[];
  refreshNonce?: number;
  onChangeTicker: (t: string) => void;
  onSendToPaper: (ticker: string) => void;
}

function renderFormattedText(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((p, idx) => {
    if (p.startsWith("**") && p.endsWith("**")) {
      return (
        <strong key={idx} style={{ color: "var(--text-strong)" }}>
          {p.slice(2, -2)}
        </strong>
      );
    }
    if (p.startsWith("`") && p.endsWith("`")) {
      return (
        <code
          key={idx}
          style={{
            background: "var(--surface)",
            border: "1px solid var(--border)",
            padding: "1px 5px",
            borderRadius: "4px",
            color: "var(--gold)",
            fontSize: "0.8rem",
          }}
        >
          {p.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{p}</span>;
  });
}

export function DeepDiveView({
  ticker,
  universe,
  horizon,
  availableTickers,
  refreshNonce = 0,
  onChangeTicker,
  onSendToPaper,
}: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [customInput, setCustomInput] = useState("");
  const [capital, setCapital] = useState(100000);
  const [detail, setDetail] = useState<AssetDetailResponse | null>(null);
  const [horizonsMatrix, setHorizonsMatrix] = useState<Array<Record<string, string | number | null>>>([]);
  const [loading, setLoading] = useState(false);
  const [matrixLoading, setMatrixLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [l2Data, setL2Data] = useState<{
    ticker: string;
    connected: boolean;
    source: string;
    error?: string;
    last_price?: number;
    best_bid?: number;
    best_ask?: number;
    mid_price?: number;
    micro_price?: number;
    spread_bps?: number;
    micro_price_dev_bps?: number;
    obi_l1?: number;
    obi_l5?: number;
    bid_depth_5_qty?: number;
    ask_depth_5_qty?: number;
  } | null>(null);

  const [l2History, setL2History] = useState<
    Array<{
      id: number;
      ts: number;
      last_price: number;
      mid_price: number;
      micro_price: number;
      spread_bps: number;
      obi_l1: number;
      obi_l5: number;
    }>
  >([]);
  const [quoteConsensus, setQuoteConsensus] = useState<{
    consensus_price: number;
    sources_used: string[];
    source_prices: Record<string, number>;
    source_spread_bps: number;
    verified: boolean;
  } | null>(null);
  const [openingGap, setOpeningGap] = useState<{
    available: boolean;
    predicted_open?: number;
    predicted_gap_pct?: number;
    gap_band_low_open?: number;
    gap_band_high_open?: number;
    direction?: string;
    oos_direction_acc_pct?: number;
    oos_mae_pct?: number;
  } | null>(null);
  const [fundamentals, setFundamentals] = useState<{
    short_name?: string | null;
    sector?: string | null;
    industry?: string | null;
    market_cap?: number | null;
    pe_trailing?: number | null;
    pe_forward?: number | null;
    pb_ratio?: number | null;
    ev_to_ebitda?: number | null;
    roe_pct?: number | null;
    debt_to_equity?: number | null;
    profit_margin_pct?: number | null;
    operating_margin_pct?: number | null;
    revenue_growth_pct?: number | null;
    dividend_yield_pct?: number | null;
    beta?: number | null;
    fifty_two_week_high?: number | null;
    fifty_two_week_low?: number | null;
    edge_scorecard?: { edge_score: number; tier: string; highlights: string[] };
    available?: boolean;
  } | null>(null);

  const [chartMarkers, setChartMarkers] = useState<ChartMarker[]>([]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetch(`/api/v1/predictions/archive?ticker=${encodeURIComponent(ticker)}&limit=30`)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
      fetch(`/api/v1/news/history?ticker=${encodeURIComponent(ticker)}&limit=25`)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
    ]).then(([predRes, newsRes]) => {
      if (cancelled) return;
      const out: ChartMarker[] = [];
      for (const p of predRes?.predictions ?? []) {
        const up = Number(p.composite_expected_ret_pct ?? 0) >= 0;
        out.push({
          date: String(p.as_of_timestamp ?? "").slice(0, 10),
          position: up ? "belowBar" : "aboveBar",
          color: up ? "#22c55e" : "#ef4444",
          shape: up ? "arrowUp" : "arrowDown",
          text: `${up ? "B" : "S"} ${Number(p.composite_expected_ret_pct ?? 0).toFixed(1)}%`,
        });
      }
      for (const n of newsRes?.events ?? newsRes?.rows ?? []) {
        const dt = String(n.published_at ?? "").slice(0, 10);
        const s = Number(n.sentiment ?? 0);
        if (!dt || Math.abs(s) < 0.35) continue;
        out.push({
          date: dt,
          position: "aboveBar",
          color: s >= 0 ? "#3b82f6" : "#f59e0b",
          shape: "circle",
          text: s >= 0 ? "News+" : "News-",
        });
      }
      setChartMarkers(out.slice(0, 40));
    });
    return () => {
      cancelled = true;
    };
  }, [ticker, refreshNonce]);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/v1/fundamentals/${encodeURIComponent(ticker)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((res) => {
        if (!cancelled) setFundamentals(res);
      })
      .catch(() => {
        if (!cancelled) setFundamentals(null);
      });
    return () => {
      cancelled = true;
    };
  }, [ticker, refreshNonce]);

  useEffect(() => {
    let cancelled = false;
    api
      .getQuoteConsensus(ticker)
      .then((res) => {
        if (!cancelled) setQuoteConsensus(res);
      })
      .catch(() => {
        if (!cancelled) setQuoteConsensus(null);
      });
    api
      .getOpeningGap(ticker)
      .then((res) => {
        if (!cancelled) setOpeningGap(res);
      })
      .catch(() => {
        if (!cancelled) setOpeningGap(null);
      });
    return () => {
      cancelled = true;
    };
  }, [ticker, refreshNonce]);

  useEffect(() => {
    let cancelled = false;
    api
      .getMarketL2(ticker)
      .then((res) => {
        if (!cancelled) setL2Data(res);
      })
      .catch(() => {
        if (!cancelled) setL2Data(null);
      });
    api
      .getMarketL2History(ticker, 8)
      .then((res) => {
        if (!cancelled) setL2History(res.snapshots || []);
      })
      .catch(() => {
        if (!cancelled) setL2History([]);
      });
    return () => {
      cancelled = true;
    };
  }, [ticker, refreshNonce]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setDetail(null);
    setHorizonsMatrix([]);
    api
      .getAssetDetail(ticker, horizon, universe, capital)
      .then((res) => {
        if (!cancelled) setDetail(res);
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
  }, [ticker, horizon, universe, refreshNonce]);

  const liveScenario = detail
    ? {
        expected_pnl: (capital * detail.report.composite_expected_ret_pct) / 100,
        low_pnl: (capital * detail.report.expected_range_low_pct) / 100,
        high_pnl: (capital * detail.report.expected_range_high_pct) / 100,
        stop_risk: -(capital * Math.abs(detail.report.stop_loss_price - detail.report.last_close)) / Math.max(detail.report.last_close, 1e-8),
        tp_reward: (capital * Math.abs(detail.report.take_profit_price - detail.report.last_close)) / Math.max(detail.report.last_close, 1e-8),
      }
    : null;

  const loadMatrix = () => {
    setMatrixLoading(true);
    api
      .getAssetHorizons(ticker, universe)
      .then((res) => setHorizonsMatrix(res.rows))
      .catch(() => {})
      .finally(() => setMatrixLoading(false));
  };

  const cur = ticker.endsWith(".NS") || ticker.endsWith(".BO") || ticker.startsWith("^NSE") ? "Rs " : "$";

  return (
    <div>
      {/* Ticker Toolbar */}
      <div className="panel" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "0.75rem" }}>
        <div className="controls">
          <span className="muted" style={{ fontSize: "0.82rem", fontWeight: 700 }}>
            ANALYZE ASSET:
          </span>
          <select value={availableTickers.includes(ticker) ? ticker : ""} onChange={(e) => e.target.value && onChangeTicker(e.target.value)}>
            {!availableTickers.includes(ticker) && <option value="">{ticker}</option>}
            {availableTickers.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
          <input
            placeholder="Custom ticker (e.g., HAL.NS, BTC-USD)"
            value={customInput}
            onChange={(e) => setCustomInput(e.target.value.toUpperCase())}
            onKeyDown={(e) => {
              if (e.key === "Enter" && customInput.trim()) {
                onChangeTicker(customInput.trim());
                setCustomInput("");
              }
            }}
          />
          <button
            className="btn"
            onClick={() => {
              if (customInput.trim()) {
                onChangeTicker(customInput.trim());
                setCustomInput("");
              }
            }}
          >
            Load Symbol
          </button>
        </div>
        <div className="controls">
          <button className="btn" onClick={loadMatrix} disabled={matrixLoading}>
            {matrixLoading ? "Computing 4 Horizons..." : "Compare All 4 Horizons"}
          </button>
          <button className="btn btn-primary" onClick={() => onSendToPaper(ticker)}>
            Trade in Paper Desk <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {error && <div className="banner-warn">{error}</div>}
      {loading && (
        <div className="panel">
          Loading live forecast, OHLCV chart &amp; SHAP drivers for <strong>{ticker}</strong>...
        </div>
      )}

      {detail && detail.report.ticker === ticker && (
        <>
          <div style={{ fontSize: "0.82rem", color: "var(--muted)", marginBottom: "0.7rem" }}>
            Closed Bar Used: <strong style={{ color: "var(--text-strong)" }}>{detail.report.as_of_timestamp}</strong> | Horizon:{" "}
            <strong style={{ color: "var(--text-strong)" }}>{detail.report.horizon_display}</strong> | Gate Check:{" "}
            <span className="warn">{detail.report.gate_reason}</span>
          </div>

          <div className="kpi-grid">
            <div className="metric-card">
              <div className="metric-label">Gate / Raw View</div>
              <div className="metric-value" style={{ fontSize: "1.08rem" }}>
                {detail.report.verdict}
              </div>
              <div className="metric-sub muted">Raw Model: {detail.report.raw_verdict}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Pred. Closing Rate</div>
              <div className={`metric-value num ${detail.report.composite_expected_ret_pct >= 0 ? "up" : "dn"}`}>
                {cur}
                {(detail.report.last_close * (1 + detail.report.composite_expected_ret_pct / 100)).toLocaleString(undefined, {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 4,
                })}
              </div>
              <div className="metric-sub muted">
                {detail.report.composite_expected_ret_pct >= 0 ? "+" : ""}
                {detail.report.composite_expected_ret_pct.toFixed(2)}% vs Prev {cur}
                {detail.report.last_close.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 })}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Upside Prob / Agree</div>
              <div className="metric-value num">{detail.report.prob_up_pct.toFixed(1)}%</div>
              <div className="metric-sub muted">{detail.report.model_agreement_pct.toFixed(0)}% of {detail.report.model_breakdown.length} model families agree</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">GARCH Annual Vol</div>
              <div className="metric-value num">{detail.report.garch_ann_vol_pct.toFixed(1)}%</div>
              <div className="metric-sub muted">21-Bar RV: {detail.report.realized_vol21_pct.toFixed(1)}%</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">ATR Risk Levels</div>
              <div className="metric-value num" style={{ fontSize: "1.02rem" }}>
                TP {detail.report.take_profit_price.toLocaleString(undefined, { maximumFractionDigits: 2 })}
              </div>
              <div className="metric-sub dn">
                Stop {detail.report.stop_loss_price.toLocaleString(undefined, { maximumFractionDigits: 2 })} | Live Alloc{" "}
                {detail.report.suggested_allocation_pct.toFixed(1)}%
              </div>
            </div>
          </div>

          {/* Multi-Source Quote Consensus & Overnight Opening-Gap Prediction */}
          {(quoteConsensus || openingGap?.available) && (
            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title">{ticker} — Verified Multi-Source Quote &amp; Tomorrow&apos;s Opening Gap</h3>
                <span className={`badge ${quoteConsensus?.verified ? "badge-pos" : "badge-neut"}`}>
                  {quoteConsensus?.verified ? "CROSS-VERIFIED" : `${quoteConsensus?.sources_used.length ?? 0} SOURCE(S)`}
                </span>
              </div>
              <div className="kpi-grid">
                {quoteConsensus && quoteConsensus.consensus_price > 0 && (
                  <div className="metric-card">
                    <div className="metric-label">Consensus Live Price</div>
                    <div className="metric-value num">
                      {quoteConsensus.consensus_price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 })}
                    </div>
                    <div className="metric-sub muted">
                      Sources: {quoteConsensus.sources_used.join(", ")} | Spread: {quoteConsensus.source_spread_bps.toFixed(1)} bps
                    </div>
                  </div>
                )}
                {openingGap?.available && (
                  <div className="metric-card">
                    <div className="metric-label">Tomorrow&apos;s Pred. Opening Rate</div>
                    <div className={`metric-value num ${(openingGap.predicted_gap_pct ?? 0) >= 0 ? "up" : "dn"}`}>
                      {Number(openingGap.predicted_open || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 })}
                    </div>
                    <div className="metric-sub muted">
                      {openingGap.direction} ({(openingGap.predicted_gap_pct ?? 0) >= 0 ? "+" : ""}
                      {Number(openingGap.predicted_gap_pct || 0).toFixed(2)}%) | OOS Dir Acc: {Number(openingGap.oos_direction_acc_pct || 0).toFixed(1)}%
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Live Level-2 Order Book Microstructure (Groww Trade API v1) */}
          {l2Data && (
            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title">
                  {ticker} — Live Level-2 Order Book Microstructure ({l2Data.connected ? "GROWW L2 LIVE" : "STANDBY"})
                </h3>
                <span className={`badge ${l2Data.connected ? "badge-pos" : "badge-neut"}`}>
                  {l2Data.connected ? l2Data.source : "Session required"}
                </span>
              </div>
              {l2Data.connected ? (
                <div className="kpi-grid">
                  <div className="metric-card">
                    <div className="metric-label">Micro-Price / Mid</div>
                    <div className="metric-value num">
                      {Number(l2Data.micro_price || 0).toLocaleString(undefined, { maximumFractionDigits: 4 })}
                    </div>
                    <div className="metric-sub muted">
                      Mid: {Number(l2Data.mid_price || 0).toLocaleString(undefined, { maximumFractionDigits: 4 })} | Dev:{" "}
                      {Number(l2Data.micro_price_dev_bps || 0).toFixed(2)} bps
                    </div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-label">Bid / Ask Spread</div>
                    <div className="metric-value num">{Number(l2Data.spread_bps || 0).toFixed(2)} bps</div>
                    <div className="metric-sub muted">
                      Bid {Number(l2Data.best_bid || 0).toFixed(2)} | Ask {Number(l2Data.best_ask || 0).toFixed(2)}
                    </div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-label">OBI L1 / L5</div>
                    <div className={`metric-value num ${Number(l2Data.obi_l5 || 0) >= 0 ? "up" : "dn"}`}>
                      {Number(l2Data.obi_l1 || 0).toFixed(3)} / {Number(l2Data.obi_l5 || 0).toFixed(3)}
                    </div>
                    <div className="metric-sub muted">
                      Bid5 {Number(l2Data.bid_depth_5_qty || 0).toLocaleString()} | Ask5{" "}
                      {Number(l2Data.ask_depth_5_qty || 0).toLocaleString()}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="muted" style={{ fontSize: "0.84rem" }}>
                  Live 5-level NSE/BSE order book depth activates automatically once your Groww session is connected in{" "}
                  <strong>Paper Trading → Groww Live Profile</strong> ({l2Data.error || "GROWW_ACCESS_TOKEN not active"}).
                </div>
              )}
              {l2History.length > 0 && (
                <div style={{ marginTop: "0.75rem", overflowX: "auto" }}>
                  <div className="metric-label" style={{ marginBottom: "0.3rem" }}>
                    Recorded L2 Snapshots ({l2History.length} latest)
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Time</th>
                        <th>LTP</th>
                        <th>Micro-Price</th>
                        <th>Spread (bps)</th>
                        <th>OBI L1</th>
                        <th>OBI L5</th>
                      </tr>
                    </thead>
                    <tbody>
                      {l2History.map((s) => (
                        <tr key={s.id}>
                          <td className="num">{new Date(s.ts * 1000).toLocaleTimeString()}</td>
                          <td className="num">{Number(s.last_price).toFixed(2)}</td>
                          <td className="num">{Number(s.micro_price).toFixed(4)}</td>
                          <td className="num">{Number(s.spread_bps).toFixed(2)}</td>
                          <td className={`num ${s.obi_l1 >= 0 ? "up" : "dn"}`}>{Number(s.obi_l1).toFixed(3)}</td>
                          <td className={`num ${s.obi_l5 >= 0 ? "up" : "dn"}`}>{Number(s.obi_l5).toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* 5 Plain-English WHY Justification Cards */}
          <div className="panel">
            <div className="panel-head">
              <h3 className="panel-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                <HelpCircle size={17} color="var(--gold)" /> Why This Signal? (Objective Evidence &amp; Risk Justification)
              </h3>
            </div>
            <div className="why-grid">
              {detail.justification.map((c) => (
                <div className="why-card" key={c.title}>
                  <div className="why-title">{c.title}</div>
                  <div className="why-body">{renderFormattedText(c.body)}</div>
                </div>
              ))}
            </div>
          </div>

          {fundamentals && fundamentals.available !== false && (fundamentals.pe_trailing != null || fundamentals.roe_pct != null || fundamentals.market_cap != null) && (
            <div className="panel" style={{ marginTop: "1rem" }}>
              <div className="panel-head">
                <h3 className="panel-title">
                  {detail.report.ticker} — Fundamentals &amp; Honest Edge Scorecard
                </h3>
                <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", fontSize: "0.8rem" }}>
                  {fundamentals.sector && <span className="muted">{fundamentals.sector}</span>}
                  {fundamentals.edge_scorecard && (
                    <span
                      className="mono"
                      style={{
                        padding: "2px 8px",
                        borderRadius: "999px",
                        background:
                          fundamentals.edge_scorecard.edge_score >= 72
                            ? "rgba(34,197,94,0.16)"
                            : fundamentals.edge_scorecard.edge_score >= 50
                              ? "rgba(59,130,246,0.16)"
                              : "rgba(239,68,68,0.16)",
                        color: "var(--text-strong)",
                        fontWeight: 600,
                      }}
                    >
                      Edge {fundamentals.edge_scorecard.edge_score}/100 ({fundamentals.edge_scorecard.tier})
                    </span>
                  )}
                </div>
              </div>
              <div className="kpi-grid" style={{ marginBottom: 0 }}>
                <div className="metric-card"><div className="metric-label">P/E (TTM / Fwd)</div><div className="metric-value num">{fundamentals.pe_trailing != null ? `${fundamentals.pe_trailing.toFixed(1)}x` : "—"} / {fundamentals.pe_forward != null ? `${fundamentals.pe_forward.toFixed(1)}x` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">P/B Ratio</div><div className="metric-value num">{fundamentals.pb_ratio != null ? `${fundamentals.pb_ratio.toFixed(2)}x` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">ROE %</div><div className="metric-value num">{fundamentals.roe_pct != null ? `${fundamentals.roe_pct.toFixed(1)}%` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">Debt / Equity</div><div className="metric-value num">{fundamentals.debt_to_equity != null ? `${fundamentals.debt_to_equity.toFixed(0)}%` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">Profit Margin</div><div className="metric-value num">{fundamentals.profit_margin_pct != null ? `${fundamentals.profit_margin_pct.toFixed(1)}%` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">Rev Growth</div><div className="metric-value num">{fundamentals.revenue_growth_pct != null ? `${fundamentals.revenue_growth_pct.toFixed(1)}%` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">EV / EBITDA</div><div className="metric-value num">{fundamentals.ev_to_ebitda != null ? `${fundamentals.ev_to_ebitda.toFixed(1)}x` : "—"}</div></div>
                <div className="metric-card"><div className="metric-label">52W Range</div><div className="metric-value num" style={{ fontSize: "0.95rem" }}>{fundamentals.fifty_two_week_low != null ? fundamentals.fifty_two_week_low.toFixed(0) : "—"} – {fundamentals.fifty_two_week_high != null ? fundamentals.fifty_two_week_high.toFixed(0) : "—"}</div></div>
              </div>
            </div>
          )}

          {/* Interactive Price History + Stop/TP Reference Lines & What-If Scenario Calculator */}
          <div className="grid-2">
            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title">{detail.report.ticker} — TradingView OHLCV &amp; ATR Guardrails</h3>
              </div>
              <CandlestickChart
                ticker={detail.report.ticker}
                data={detail.history}
                stopLoss={detail.report.stop_loss_price}
                takeProfit={detail.report.take_profit_price}
                markers={chartMarkers}
              />
            </div>

            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title" style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                  <Calculator size={17} color="var(--gold)" /> What-If Position Risk &amp; Return Calculator
                </h3>
                <div className="controls">
                  <span className="muted" style={{ fontSize: "0.78rem" }}>Capital ({cur}):</span>
                  <input
                    type="number"
                    min={1000}
                    step={5000}
                    value={capital}
                    onChange={(e) => setCapital(Math.max(0, Number(e.target.value)))}
                    style={{ width: "120px" }}
                  />
                </div>
              </div>
              {liveScenario && (
                <div className="kpi-grid" style={{ marginBottom: 0 }}>
                  <div className="metric-card">
                    <div className="metric-label">Expected Move</div>
                    <div className={`metric-value num ${liveScenario.expected_pnl >= 0 ? "up" : "dn"}`}>
                      {cur}
                      {liveScenario.expected_pnl >= 0 ? "+" : ""}
                      {liveScenario.expected_pnl.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </div>
                    <div className="metric-sub muted">{detail.report.composite_expected_ret_pct.toFixed(2)}%</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-label">1-Sigma Band</div>
                    <div className="metric-value num" style={{ fontSize: "1.05rem" }}>
                      {cur}
                      {liveScenario.low_pnl.toLocaleString(undefined, { maximumFractionDigits: 0 })} to +
                      {liveScenario.high_pnl.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </div>
                    <div className="metric-sub muted">
                      [{detail.report.expected_range_low_pct.toFixed(2)}%, {detail.report.expected_range_high_pct.toFixed(2)}%]
                    </div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-label">ATR Stop Risk</div>
                    <div className="metric-value num dn">
                      {cur}
                      {liveScenario.stop_risk.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </div>
                    <div className="metric-sub muted">If stopped @ {detail.report.stop_loss_price}</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-label">ATR Target Reward</div>
                    <div className="metric-value num up">
                      +{cur}
                      {liveScenario.tp_reward.toLocaleString(undefined, { maximumFractionDigits: 0 })}
                    </div>
                    <div className="metric-sub muted">If hit @ {detail.report.take_profit_price}</div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 6-Model Breakdown & Local SHAP Feature Drivers */}
          <div className="grid-2">
            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title">{detail.report.model_breakdown.length}-Model Family Breakdown</h3>
              </div>
              <div style={{ width: "100%", height: "255px", marginBottom: "0.6rem" }}>
                <ResponsiveContainer>
                  <BarChart data={detail.report.model_breakdown} margin={{ top: 8, right: 12, left: 4, bottom: 18 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                    <XAxis
                      dataKey="model"
                      interval={0}
                      angle={-18}
                      textAnchor="end"
                      height={60}
                      tick={{ fill: pal.tick, fontSize: 10 }}
                      tickFormatter={(v: string) =>
                        v
                          .replace(" (Leaf-wise GBDT)", "")
                          .replace(" (Depth-wise GBDT)", "")
                          .replace(" (Regularized Binned)", "")
                          .replace(" / Logistic Baseline", "")
                          .replace("Cross-Sectional & HFT Flow Alpha", "CS & HFT Alpha")
                          .replace("Classical Multi-Signal Quant", "Classical Quant")
                          .replace("Regularized Neural MLP", "Neural MLP")
                          .replace("ExtraTrees Ensemble", "ExtraTrees")
                      }
                    />
                    <YAxis
                      tick={{ fill: pal.tick, fontSize: 11 }}
                      tickFormatter={(v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                      itemStyle={{ color: pal.tooltipText }}
                      labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                      formatter={(val: number) => [`${Number(val) >= 0 ? "+" : ""}${Number(val).toFixed(2)}%`, "Expected Move"]}
                      cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                    />
                    <ReferenceLine y={0} stroke={pal.refLine} strokeWidth={1.5} />
                    <Bar dataKey="expected_ret_pct" name="Expected Move %" radius={[4, 4, 0, 0]} maxBarSize={46}>
                      <LabelList
                        dataKey="expected_ret_pct"
                        position="top"
                        formatter={(v: number) => `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%`}
                        style={{ fill: pal.tickStrong, fontSize: 10, fontFamily: "'JetBrains Mono', monospace" }}
                      />
                      {detail.report.model_breakdown.map((entry, idx) => (
                        <Cell key={idx} fill={entry.expected_ret_pct >= 0 ? pal.green : pal.red} fillOpacity={0.9} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Model Family</th>
                      <th>Weight</th>
                      <th>Exp. Return</th>
                      <th>Up Prob</th>
                      <th>Signal</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.report.model_breakdown.map((m) => (
                      <tr key={m.model}>
                        <td>{m.model}</td>
                        <td className="num">{m.ensemble_weight.toFixed(1)}%</td>
                        <td className={`num ${m.expected_ret_pct >= 0 ? "up" : "dn"}`}>
                          {m.expected_ret_pct >= 0 ? "+" : ""}
                          {m.expected_ret_pct.toFixed(2)}%
                        </td>
                        <td className="num">{m.prob_up_pct.toFixed(1)}%</td>
                        <td>
                          <span className={`badge ${m.signal === "BULLISH" ? "badge-bull" : m.signal === "BEARISH" ? "badge-bear" : "badge-neut"}`}>
                            {m.signal}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title">Top Local Feature Attribution (SHAP)</h3>
              </div>
              {detail.drivers.length > 0 ? (
                <>
                  <div style={{ width: "100%", height: "255px", marginBottom: "0.6rem" }}>
                    <ResponsiveContainer>
                      <BarChart data={[...detail.drivers].reverse()} layout="vertical" margin={{ top: 8, right: 48, left: 8, bottom: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} horizontal={false} />
                        <XAxis type="number" tick={{ fill: pal.tick, fontSize: 10 }} tickFormatter={(v: number) => v.toFixed(2)} />
                        <YAxis type="category" dataKey="label" width={180} tick={{ fill: pal.tickStrong, fontSize: 10 }} />
                        <Tooltip
                          contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                          itemStyle={{ color: pal.tooltipText }}
                          labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                          formatter={(val: number) => [`${Number(val) >= 0 ? "+" : ""}${Number(val).toFixed(4)}`, "SHAP Impact"]}
                          cursor={{ fill: "rgba(148, 163, 184, 0.14)" }}
                        />
                        <ReferenceLine x={0} stroke={pal.refLine} strokeWidth={1.5} />
                        <Bar dataKey="shap_impact" name="SHAP Impact" radius={[0, 4, 4, 0]} maxBarSize={20}>
                          <LabelList
                            dataKey="shap_impact"
                            position="right"
                            formatter={(v: number) => `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(3)}`}
                            style={{ fill: pal.tickStrong, fontSize: 9.5, fontFamily: "'JetBrains Mono', monospace" }}
                          />
                          {[...detail.drivers].reverse().map((d, idx) => (
                            <Cell key={idx} fill={d.shap_impact >= 0 ? pal.green : pal.red} fillOpacity={0.9} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          <th>Driver</th>
                          <th>Value</th>
                          <th>Impact</th>
                          <th>Direction</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.drivers.map((d) => (
                          <tr key={d.feature}>
                            <td>{d.label}</td>
                            <td className="num muted">{d.value ?? "N/A"}</td>
                            <td className={`num ${d.shap_impact >= 0 ? "up" : "dn"}`}>
                              {d.shap_impact >= 0 ? "+" : ""}
                              {d.shap_impact.toFixed(4)}
                            </td>
                            <td>{d.direction}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <div className="muted">SHAP drivers unavailable for this model family.</div>
              )}
            </div>
          </div>

          {horizonsMatrix.length > 0 && (
            <div className="panel">
              <div className="panel-head">
                <h3 className="panel-title">4-Horizon Consensus Matrix ({ticker})</h3>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Horizon</th>
                      <th>Gate Status</th>
                      <th>Model View</th>
                      <th>Est. Move %</th>
                      <th>Prob Up %</th>
                      <th>Consensus %</th>
                      <th>GARCH Vol %</th>
                      <th>OOS Sharpe</th>
                    </tr>
                  </thead>
                  <tbody>
                    {horizonsMatrix.map((row) => (
                      <tr key={String(row.horizon_name)}>
                        <td style={{ fontWeight: 700 }}>{row.horizon}</td>
                        <td>
                          <span className="badge badge-gate">{row.verdict}</span>
                        </td>
                        <td>{row.raw_verdict}</td>
                        <td className={`num ${Number(row.composite_ret_pct) >= 0 ? "up" : "dn"}`}>
                          {Number(row.composite_ret_pct) >= 0 ? "+" : ""}
                          {Number(row.composite_ret_pct).toFixed(2)}%
                        </td>
                        <td className="num">{Number(row.prob_up_pct).toFixed(1)}%</td>
                        <td className="num">{Number(row.consensus_pct).toFixed(0)}%</td>
                        <td className="num">{Number(row.garch_vol_pct).toFixed(1)}%</td>
                        <td className="num">{row.oos_sharpe ?? "N/A"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
