import { useEffect, useState, type ReactNode } from "react";
import { Maximize2, Minimize2, ZoomIn, ZoomOut } from "lucide-react";

interface Props {
  title: string;
  subtitle?: string;
  children: ReactNode;
}

/**
 * Reusable distraction-free focus/expand wrapper for tables and panels.
 * Click Expand to view full-screen with A-/A+ font zoom; press Esc to close.
 */
export function FocusableTableCard({ title, subtitle, children }: Props) {
  const [expanded, setExpanded] = useState(false);
  const [zoom, setZoom] = useState(100);

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  const controls = (
    <div style={{ display: "flex", alignItems: "center", gap: "0.3rem" }}>
      {expanded && (
        <>
          <button
            type="button"
            className="btn"
            title="Decrease table text size"
            onClick={() => setZoom((z) => Math.max(80, z - 10))}
            style={{ padding: "3px 6px", display: "inline-flex", alignItems: "center" }}
          >
            <ZoomOut size={13} />
          </button>
          <span className="mono muted" style={{ fontSize: "0.72rem", minWidth: "36px", textAlign: "center" }}>
            {zoom}%
          </span>
          <button
            type="button"
            className="btn"
            title="Increase table text size"
            onClick={() => setZoom((z) => Math.min(140, z + 10))}
            style={{ padding: "3px 6px", display: "inline-flex", alignItems: "center" }}
          >
            <ZoomIn size={13} />
          </button>
        </>
      )}
      <button
        type="button"
        className="btn"
        title={expanded ? "Exit focus mode (Esc)" : "Expand table (focus mode)"}
        onClick={() => setExpanded((v) => !v)}
        style={{ padding: "3px 8px", display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.72rem" }}
      >
        {expanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
        <span>{expanded ? "Exit" : "Expand"}</span>
      </button>
    </div>
  );

  if (expanded) {
    return (
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        style={{
          position: "fixed",
          inset: 0,
          zIndex: 9998,
          background: "rgba(0,0,0,0.72)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: "1rem",
        }}
        onClick={(e) => {
          if (e.target === e.currentTarget) setExpanded(false);
        }}
      >
        <div
          className="panel"
          style={{
            width: "96vw",
            height: "92vh",
            display: "flex",
            flexDirection: "column",
            background: "var(--card-bg, var(--surface))",
            overflow: "hidden",
          }}
        >
          <div className="panel-head" style={{ flexWrap: "wrap", gap: "0.5rem" }}>
            <div>
              <h3 className="panel-title" style={{ margin: 0 }}>{title}</h3>
              {subtitle && <span className="muted" style={{ fontSize: "0.76rem" }}>{subtitle}</span>}
            </div>
            {controls}
          </div>
          <div style={{ flex: 1, overflow: "auto", fontSize: `${zoom}%` }}>
            {children}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div style={{ position: "relative" }}>
      <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: "0.35rem" }}>
        {controls}
      </div>
      {children}
    </div>
  );
}
