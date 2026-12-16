import { useEffect, useState } from "react";

export function useIsDarkTheme(): boolean {
  const [isDark, setIsDark] = useState(
    () => typeof document !== "undefined" && document.documentElement.getAttribute("data-theme") === "dark",
  );

  useEffect(() => {
    const el = document.documentElement;
    const obs = new MutationObserver(() => {
      setIsDark(el.getAttribute("data-theme") === "dark");
    });
    obs.observe(el, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);

  return isDark;
}

export function getChartPalette(isDark: boolean) {
  if (isDark) {
    // Apple x J.P. Morgan Midnight Slate Dark Mode
    return {
      grid: "rgba(148, 163, 184, 0.12)",
      axis: "#334155",
      tick: "#94a3b8",
      tickStrong: "#f1f5f9",
      refLine: "#475569",
      tooltipBg: "#111827",
      tooltipBorder: "#334155",
      tooltipText: "#f1f5f9",
      accent: "#3b82f6",
      accentSoft: "rgba(59, 130, 246, 0.18)",
      green: "#10b981",
      greenSoft: "rgba(16, 185, 129, 0.24)",
      red: "#f43f5e",
      redSoft: "rgba(244, 63, 94, 0.24)",
      amber: "#f59e0b",
      series: ["#3b82f6", "#10b981", "#f59e0b", "#60a5fa", "#f43f5e", "#8b5cf6", "#14b8a6", "#94a3b8"],
    };
  }
  // Apple x Google x J.P. Morgan Clean Alabaster Light Mode
  return {
    grid: "rgba(15, 23, 42, 0.07)",
    axis: "#cbd5e1",
    tick: "#475569",
    tickStrong: "#0f172a",
    refLine: "#94a3b8",
    tooltipBg: "#ffffff",
    tooltipBorder: "#cbd5e1",
    tooltipText: "#0f172a",
    accent: "#1d4ed8",
    accentSoft: "rgba(29, 78, 216, 0.10)",
    green: "#059669",
    greenSoft: "rgba(5, 150, 105, 0.20)",
    red: "#dc2626",
    redSoft: "rgba(220, 38, 38, 0.18)",
    amber: "#d97706",
    series: ["#1d4ed8", "#059669", "#d97706", "#0284c7", "#dc2626", "#4f46e5", "#0d9488", "#475569"],
  };
}
