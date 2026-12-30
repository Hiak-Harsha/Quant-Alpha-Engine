import { useEffect, useMemo, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  HistogramSeries,
  LineSeries,
  createChart,
  createSeriesMarkers,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import { Maximize2, Minimize2 } from "lucide-react";
import { getChartPalette, useIsDarkTheme } from "../theme";

export interface BarPoint {
  date: string;
  open?: number;
  high?: number;
  low?: number;
  close: number;
  volume?: number;
  chg_pct?: number;
}

export interface ChartMarker {
  date: string;
  position: "aboveBar" | "belowBar";
  color: string;
  shape: "arrowUp" | "arrowDown" | "circle";
  text: string;
}

interface Props {
  ticker?: string;
  data: BarPoint[];
  stopLoss?: number;
  takeProfit?: number;
  height?: number;
  markers?: ChartMarker[];
}

interface TimeframeOption {
  label: string;
  range: string;
  interval: string;
  intraday: boolean;
}

const TIMEFRAMES: TimeframeOption[] = [
  { label: "1D", range: "1d", interval: "5m", intraday: true },
  { label: "5D", range: "5d", interval: "15m", intraday: true },
  { label: "1M", range: "1mo", interval: "1h", intraday: true },
  { label: "3M", range: "3mo", interval: "1d", intraday: false },
  { label: "6M", range: "6mo", interval: "1d", intraday: false },
  { label: "1Y", range: "1y", interval: "1d", intraday: false },
  { label: "5Y", range: "5y", interval: "1wk", intraday: false },
  { label: "MAX", range: "max", interval: "1wk", intraday: false },
];

type OverlayKey = "sma20" | "sma50" | "ema12" | "vwap" | "bb" | "sr";

function calcBollinger(bars: BarPoint[], period = 20, mult = 2): { upper: Array<number | null>; lower: Array<number | null> } {
  const upper: Array<number | null> = new Array(bars.length).fill(null);
  const lower: Array<number | null> = new Array(bars.length).fill(null);
  for (let i = period - 1; i < bars.length; i++) {
    let sum = 0;
    for (let j = i - period + 1; j <= i; j++) sum += bars[j].close;
    const mean = sum / period;
    let varSum = 0;
    for (let j = i - period + 1; j <= i; j++) varSum += (bars[j].close - mean) ** 2;
    const std = Math.sqrt(varSum / period);
    upper[i] = mean + mult * std;
    lower[i] = mean - mult * std;
  }
  return { upper, lower };
}

function calcRSI14(bars: BarPoint[]): Array<number | null> {
  const out: Array<number | null> = new Array(bars.length).fill(null);
  if (bars.length < 15) return out;
  let gain = 0;
  let loss = 0;
  for (let i = 1; i <= 14; i++) {
    const d = bars[i].close - bars[i - 1].close;
    if (d >= 0) gain += d;
    else loss -= d;
  }
  let avgG = gain / 14;
  let avgL = loss / 14;
  out[14] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  for (let i = 15; i < bars.length; i++) {
    const d = bars[i].close - bars[i - 1].close;
    avgG = (avgG * 13 + Math.max(d, 0)) / 14;
    avgL = (avgL * 13 + Math.max(-d, 0)) / 14;
    out[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  }
  return out;
}

function toChartTime(dateStr: string, intraday: boolean): Time | null {
  const s = String(dateStr).trim();
  if (!intraday && /^\d{4}-\d{2}-\d{2}/.test(s)) {
    return s.slice(0, 10) as Time;
  }
  const normalized = s.includes("T") ? s : s.replace(" ", "T");
  const iso = /[Z+-]\d{2}:?\d{2}$/.test(normalized) ? normalized : `${normalized}Z`;
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return null;
  return Math.floor(ms / 1000) as UTCTimestamp;
}

function calcSMA(bars: BarPoint[], period: number): Array<number | null> {
  const out: Array<number | null> = new Array(bars.length).fill(null);
  let sum = 0;
  for (let i = 0; i < bars.length; i++) {
    sum += bars[i].close;
    if (i >= period) sum -= bars[i - period].close;
    if (i >= period - 1) out[i] = sum / period;
  }
  return out;
}

function calcEMA(bars: BarPoint[], period: number): Array<number | null> {
  const out: Array<number | null> = new Array(bars.length).fill(null);
  const k = 2 / (period + 1);
  let ema = 0;
  for (let i = 0; i < bars.length; i++) {
    const c = bars[i].close;
    if (i === 0) {
      ema = c;
    } else {
      ema = c * k + ema * (1 - k);
    }
    if (i >= period - 1) out[i] = ema;
  }
  return out;
}

function calcVWAP(bars: BarPoint[]): Array<number | null> {
  const out: Array<number | null> = new Array(bars.length).fill(null);
  let cumPV = 0;
  let cumV = 0;
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const h = b.high ?? b.close;
    const l = b.low ?? b.close;
    const tp = (h + l + b.close) / 3;
    const v = b.volume ?? 0;
    if (v > 0) {
      cumPV += tp * v;
      cumV += v;
    }
    out[i] = cumV > 0 ? cumPV / cumV : null;
  }
  return out;
}

function fmtVol(v: number): string {
  if (!Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1e7) return `${(v / 1e7).toFixed(2)}Cr`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

function ChartSurface({
  bars,
  intraday,
  stopLoss,
  takeProfit,
  height,
  overlays,
  markers,
  onHoverBar,
}: {
  bars: BarPoint[];
  intraday: boolean;
  stopLoss?: number;
  takeProfit?: number;
  height: number;
  overlays: Record<OverlayKey, boolean>;
  markers?: ChartMarker[];
  onHoverBar: (b: BarPoint | null) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const isDark = useIsDarkTheme();

  const prepared = useMemo(() => {
    const seen = new Set<string>();
    const aligned: BarPoint[] = [];
    const times: Time[] = [];
    for (const d of bars) {
      const t = toChartTime(d.date, intraday);
      if (t === null) continue;
      const key = String(t);
      if (seen.has(key)) continue;
      seen.add(key);
      aligned.push(d);
      times.push(t);
    }
    return { aligned, times };
  }, [bars, intraday]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || prepared.aligned.length === 0) return;

    const pal = getChartPalette(isDark);
    const chart = createChart(el, {
      width: el.clientWidth,
      height,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor: pal.tick,
        fontFamily: "'JetBrains Mono', monospace",
      },
      grid: {
        vertLines: { color: pal.grid },
        horzLines: { color: pal.grid },
      },
      crosshair: { mode: 1 },
      rightPriceScale: { borderColor: pal.axis },
      timeScale: { borderColor: pal.axis, timeVisible: intraday, secondsVisible: false },
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: pal.green,
      downColor: pal.red,
      borderVisible: false,
      wickUpColor: pal.green,
      wickDownColor: pal.red,
    });

    const volSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

    const byTime = new Map<string, BarPoint>();
    const candles = prepared.aligned.map((d, i) => {
      const t = prepared.times[i];
      const o = d.open ?? d.close;
      const h = d.high ?? Math.max(o, d.close);
      const l = d.low ?? Math.min(o, d.close);
      byTime.set(String(t), d);
      return { time: t, open: o, high: h, low: l, close: d.close };
    });

    const vols = prepared.aligned.map((d, i) => {
      const o = d.open ?? d.close;
      return {
        time: prepared.times[i],
        value: d.volume ?? 0,
        color: d.close >= o ? pal.greenSoft : pal.redSoft,
      };
    });

    candleSeries.setData(candles);
    volSeries.setData(vols);

    const addOverlay = (values: Array<number | null>, color: string, lineStyle = 0) => {
      const pts = values
        .map((v, i) => (v !== null && Number.isFinite(v) ? { time: prepared.times[i], value: v } : null))
        .filter((x): x is { time: Time; value: number } => x !== null);
      if (pts.length > 1) {
        const s = chart.addSeries(LineSeries, {
          color,
          lineWidth: 1,
          lineStyle,
          priceLineVisible: false,
          lastValueVisible: false,
        });
        s.setData(pts);
      }
    };

    if (overlays.sma20) addOverlay(calcSMA(prepared.aligned, 20), "#3b82f6");
    if (overlays.sma50) addOverlay(calcSMA(prepared.aligned, 50), "#f59e0b");
    if (overlays.ema12) addOverlay(calcEMA(prepared.aligned, 12), "#8b5cf6");
    if (overlays.vwap) addOverlay(calcVWAP(prepared.aligned), "#06b6d4", 2);
    if (overlays.bb) {
      const bb = calcBollinger(prepared.aligned, 20, 2);
      addOverlay(bb.upper, "rgba(148,163,184,0.75)", 2);
      addOverlay(bb.lower, "rgba(148,163,184,0.75)", 2);
    }
    if (overlays.sr && prepared.aligned.length >= 10) {
      const recent = prepared.aligned.slice(-60);
      const resLevel = Math.max(...recent.map((b) => b.high ?? b.close));
      const supLevel = Math.min(...recent.map((b) => b.low ?? b.close));
      candleSeries.createPriceLine({
        price: resLevel,
        color: "#f59e0b",
        lineWidth: 1,
        lineStyle: 3,
        axisLabelVisible: true,
        title: "Res",
      });
      candleSeries.createPriceLine({
        price: supLevel,
        color: "#06b6d4",
        lineWidth: 1,
        lineStyle: 3,
        axisLabelVisible: true,
        title: "Sup",
      });
    }

    if (takeProfit && takeProfit > 0) {
      candleSeries.createPriceLine({
        price: takeProfit,
        color: pal.green,
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title: "ATR Target",
      });
    }
    if (stopLoss && stopLoss > 0) {
      candleSeries.createPriceLine({
        price: stopLoss,
        color: pal.red,
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title: "ATR Stop",
      });
    }

    if (markers && markers.length > 0 && !intraday) {
      const timeSet = new Set(prepared.times.map((t) => String(t)));
      const mapped: SeriesMarker<Time>[] = [];
      for (const m of markers) {
        const key = String(m.date).slice(0, 10);
        if (!timeSet.has(key)) continue;
        mapped.push({
          time: key as Time,
          position: m.position,
          color: m.color,
          shape: m.shape,
          text: m.text,
        });
      }
      if (mapped.length > 0) {
        mapped.sort((a, b) => String(a.time).localeCompare(String(b.time)));
        createSeriesMarkers(candleSeries, mapped);
      }
    }

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        onHoverBar(null);
        return;
      }
      const hit = byTime.get(String(param.time));
      onHoverBar(hit ?? null);
    });

    chart.timeScale().fitContent();

    const ro = new ResizeObserver(() => {
      if (containerRef.current) {
        chart.applyOptions({ width: containerRef.current.clientWidth });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [prepared, stopLoss, takeProfit, isDark, height, intraday, overlays, markers, onHoverBar]);

  return <div ref={containerRef} style={{ width: "100%", height: `${height}px` }} />;
}

export function CandlestickChart({ ticker, data, stopLoss, takeProfit, height = 310, markers }: Props) {
  const [selectedTf, setSelectedTf] = useState<string>("DEFAULT");
  const [fetchedBars, setFetchedBars] = useState<BarPoint[] | null>(null);
  const [fetchedIntraday, setFetchedIntraday] = useState(false);
  const [loadingTf, setLoadingTf] = useState(false);
  const [tfError, setTfError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [hovered, setHovered] = useState<BarPoint | null>(null);
  const [overlays, setOverlays] = useState<Record<OverlayKey, boolean>>({
    sma20: true,
    sma50: false,
    ema12: false,
    vwap: false,
    bb: false,
    sr: false,
  });

  useEffect(() => {
    setSelectedTf("DEFAULT");
    setFetchedBars(null);
    setFetchedIntraday(false);
    setTfError(null);
    setHovered(null);
  }, [ticker]);

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  const activeBars = fetchedBars ?? data;
  const rsiSeries = useMemo(() => calcRSI14(activeBars), [activeBars]);
  const activeBar = hovered ?? (activeBars.length > 0 ? activeBars[activeBars.length - 1] : null);
  const activeRsi = useMemo(() => {
    if (!activeBar) return null;
    const idx = activeBars.indexOf(activeBar);
    return idx >= 0 ? rsiSeries[idx] : rsiSeries[rsiSeries.length - 1] ?? null;
  }, [activeBar, activeBars, rsiSeries]);
  const activeChangePct = useMemo(() => {
    if (!activeBar) return 0;
    if (typeof activeBar.chg_pct === "number") return activeBar.chg_pct;
    const o = activeBar.open ?? activeBar.close;
    return o > 0 ? ((activeBar.close - o) / o) * 100 : 0;
  }, [activeBar]);

  const handleSelectTf = async (tf: TimeframeOption) => {
    if (!ticker) return;
    setSelectedTf(tf.label);
    setLoadingTf(true);
    setTfError(null);
    try {
      const res = await fetch(
        `/api/v1/market/history/${encodeURIComponent(ticker)}?range=${encodeURIComponent(tf.range)}&interval=${encodeURIComponent(tf.interval)}`
      );
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const json = await res.json();
      setFetchedBars(Array.isArray(json.bars) ? json.bars : []);
      setFetchedIntraday(Boolean(json.is_intraday));
    } catch (err) {
      setTfError(err instanceof Error ? err.message : "Failed to load timeframe");
    } finally {
      setLoadingTf(false);
    }
  };

  const toggleOverlay = (key: OverlayKey) => {
    setOverlays((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const toolbar = (
    <div
      style={{
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "0.45rem",
        marginBottom: "0.45rem",
        fontSize: "0.73rem",
      }}
    >
      <div style={{ display: "flex", gap: "0.25rem", flexWrap: "wrap", alignItems: "center" }}>
        {ticker &&
          TIMEFRAMES.map((tf) => {
            const active = selectedTf === tf.label;
            return (
              <button
                key={tf.label}
                type="button"
                onClick={() => handleSelectTf(tf)}
                style={{
                  padding: "2px 7px",
                  borderRadius: "4px",
                  border: `1px solid ${active ? "var(--accent, #2563eb)" : "var(--border)"}`,
                  background: active ? "var(--accent, #2563eb)" : "var(--surface)",
                  color: active ? "#fff" : "var(--text)",
                  cursor: "pointer",
                  fontSize: "0.71rem",
                  fontWeight: active ? 600 : 500,
                }}
              >
                {tf.label}
              </button>
            );
          })}
        {loadingTf && <span className="muted">Loading…</span>}
        {tfError && <span style={{ color: "var(--red, #ef4444)" }}>{tfError}</span>}
      </div>

      <div style={{ display: "flex", gap: "0.25rem", alignItems: "center", flexWrap: "wrap" }}>
        {(
          [
            ["sma20", "SMA20"],
            ["sma50", "SMA50"],
            ["ema12", "EMA12"],
            ["vwap", "VWAP"],
            ["bb", "BB"],
            ["sr", "S/R"],
          ] as Array<[OverlayKey, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => toggleOverlay(key)}
            style={{
              padding: "2px 6px",
              borderRadius: "4px",
              border: "1px solid var(--border)",
              background: overlays[key] ? "rgba(59,130,246,0.16)" : "transparent",
              color: overlays[key] ? "var(--text-strong)" : "var(--text-muted, var(--text))",
              cursor: "pointer",
              fontSize: "0.69rem",
            }}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          title={expanded ? "Collapse chart (Esc)" : "Expand chart"}
          onClick={() => setExpanded((v) => !v)}
          style={{
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            padding: "3px 6px",
            borderRadius: "4px",
            border: "1px solid var(--border)",
            background: "var(--surface)",
            color: "var(--text-strong)",
            cursor: "pointer",
          }}
        >
          {expanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
        </button>
      </div>
    </div>
  );

  const hud = activeBar && (
    <div
      className="num"
      style={{
        display: "flex",
        flexWrap: "wrap",
        gap: "0.7rem",
        fontSize: "0.72rem",
        marginBottom: "0.35rem",
        fontFamily: "'JetBrains Mono', monospace",
        color: "var(--text)",
      }}
    >
      <strong style={{ color: "var(--text-strong)" }}>{activeBar.date.replace("T", " ")}</strong>
      <span>O: {(activeBar.open ?? activeBar.close).toFixed(2)}</span>
      <span>H: {(activeBar.high ?? activeBar.close).toFixed(2)}</span>
      <span>L: {(activeBar.low ?? activeBar.close).toFixed(2)}</span>
      <span>C: {activeBar.close.toFixed(2)}</span>
      <span className={activeChangePct >= 0 ? "up" : "dn"}>
        Δ: {activeChangePct >= 0 ? "+" : ""}
        {activeChangePct.toFixed(2)}%
      </span>
      <span>Vol: {fmtVol(activeBar.volume ?? 0)}</span>
      {activeRsi !== null && Number.isFinite(activeRsi) && (
        <span style={{ color: activeRsi >= 70 ? "#ef4444" : activeRsi <= 30 ? "#22c55e" : "var(--text)" }}>
          RSI14: {activeRsi.toFixed(1)}
        </span>
      )}
    </div>
  );

  if (expanded) {
    return (
      <div
        role="dialog"
        aria-modal="true"
        style={{
          position: "fixed",
          inset: 0,
          zIndex: 9999,
          background: "rgba(0,0,0,0.68)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: "1.25rem",
        }}
        onClick={(e) => {
          if (e.target === e.currentTarget) setExpanded(false);
        }}
      >
        <div
          className="panel"
          style={{
            width: "min(96vw, 1500px)",
            height: "min(90vh, 860px)",
            display: "flex",
            flexDirection: "column",
            padding: "1rem 1.2rem",
            background: "var(--card-bg, var(--surface))",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.4rem" }}>
            <h3 className="panel-title" style={{ margin: 0 }}>
              {ticker ?? "Stock"} — Expanded Candlestick Inspector
            </h3>
          </div>
          {toolbar}
          {hud}
          <div style={{ flex: 1, minHeight: 0 }}>
            <ChartSurface
              bars={activeBars}
              intraday={fetchedIntraday}
              stopLoss={stopLoss}
              takeProfit={takeProfit}
              height={Math.max(460, window.innerHeight * 0.66)}
              overlays={overlays}
              markers={markers}
              onHoverBar={setHovered}
            />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div>
      {toolbar}
      {hud}
      <ChartSurface
        bars={activeBars}
        intraday={fetchedIntraday}
        stopLoss={stopLoss}
        takeProfit={takeProfit}
        height={height}
        overlays={overlays}
        markers={markers}
        onHoverBar={setHovered}
      />
    </div>
  );
}
