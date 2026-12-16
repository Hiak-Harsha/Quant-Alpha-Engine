import { useEffect, useRef } from "react";
import { CandlestickSeries, ColorType, HistogramSeries, createChart, type Time } from "lightweight-charts";
import { getChartPalette, useIsDarkTheme } from "../theme";

interface BarPoint {
  date: string;
  open?: number;
  high?: number;
  low?: number;
  close: number;
  volume?: number;
}

interface Props {
  data: BarPoint[];
  stopLoss?: number;
  takeProfit?: number;
}

export function CandlestickChart({ data, stopLoss, takeProfit }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const isDark = useIsDarkTheme();

  useEffect(() => {
    const el = containerRef.current;
    if (!el || data.length === 0) return;

    const pal = getChartPalette(isDark);
    const gridColor = pal.grid;
    const axisBorder = pal.axis;
    const textColor = pal.tick;
    const upHex = pal.green;
    const dnHex = pal.red;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: 290,
      layout: {
        background: { type: ColorType.Solid, color: "transparent" },
        textColor,
        fontFamily: "'JetBrains Mono', monospace",
      },
      grid: {
        vertLines: { color: gridColor },
        horzLines: { color: gridColor },
      },
      rightPriceScale: { borderColor: axisBorder },
      timeScale: { borderColor: axisBorder, timeVisible: true },
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: upHex,
      downColor: dnHex,
      borderVisible: false,
      wickUpColor: upHex,
      wickDownColor: dnHex,
    });

    const volSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });

    const seen = new Set<string>();
    const candles: Array<{ time: Time; open: number; high: number; low: number; close: number }> = [];
    const vols: Array<{ time: Time; value: number; color: string }> = [];

    for (const d of data) {
      const tKey = String(d.date).slice(0, 10);
      if (seen.has(tKey)) continue;
      seen.add(tKey);
      const o = d.open ?? d.close;
      const h = d.high ?? Math.max(o, d.close);
      const l = d.low ?? Math.min(o, d.close);
      candles.push({ time: tKey as Time, open: o, high: h, low: l, close: d.close });
      vols.push({
        time: tKey as Time,
        value: d.volume ?? 0,
        color: d.close >= o ? pal.greenSoft : pal.redSoft,
      });
    }

    candleSeries.setData(candles);
    volSeries.setData(vols);

    if (takeProfit && takeProfit > 0) {
      candleSeries.createPriceLine({
        price: takeProfit,
        color: upHex,
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title: "ATR Target",
      });
    }
    if (stopLoss && stopLoss > 0) {
      candleSeries.createPriceLine({
        price: stopLoss,
        color: dnHex,
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title: "ATR Stop",
      });
    }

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
  }, [data, stopLoss, takeProfit, isDark]);

  return <div ref={containerRef} style={{ width: "100%", height: "290px" }} />;
}
