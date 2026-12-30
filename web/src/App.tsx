import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Briefcase,
  Compass,
  Cpu,
  FlaskConical,
  Library,
  Microscope,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Search,
  ShieldAlert,
  SlidersHorizontal,
  Sun,
  X,
} from "lucide-react";
import { api } from "./api";
import { ErrorBoundary } from "./components/ErrorBoundary";
import type { ConfigResponse, ScanResponse } from "./types";

const AlphaDiscoveryView = lazy(() => import("./components/AlphaDiscoveryView").then((m) => ({ default: m.AlphaDiscoveryView })));
const BacktestView = lazy(() => import("./components/BacktestView").then((m) => ({ default: m.BacktestView })));
const DeepDiveView = lazy(() => import("./components/DeepDiveView").then((m) => ({ default: m.DeepDiveView })));
const GuideAuditView = lazy(() => import("./components/GuideAuditView").then((m) => ({ default: m.GuideAuditView })));
const MarketRadar = lazy(() => import("./components/MarketRadar").then((m) => ({ default: m.MarketRadar })));
const ModelObservatoryView = lazy(() => import("./components/ModelObservatoryView").then((m) => ({ default: m.ModelObservatoryView })));
const PaperDeskView = lazy(() => import("./components/PaperDeskView").then((m) => ({ default: m.PaperDeskView })));
const PortfolioRiskView = lazy(() => import("./components/PortfolioRiskView").then((m) => ({ default: m.PortfolioRiskView })));
const PredictionLabView = lazy(() => import("./components/PredictionLabView").then((m) => ({ default: m.PredictionLabView })));
const ResearchLibraryView = lazy(() => import("./components/ResearchLibraryView").then((m) => ({ default: m.ResearchLibraryView })));

type TabId = "radar" | "deep_dive" | "predictions" | "alpha" | "backtest" | "risk" | "paper" | "models" | "research" | "guide";
type MarketScope = "INDIA" | "US" | "CROSS";

const MARKET_DEFAULT_UNIVERSE: Record<MarketScope, string> = {
  INDIA: "india_market_gold_silver",
  US: "us_equities",
  CROSS: "diversified_all",
};

export default function App() {
  const [config, setConfig] = useState<ConfigResponse | null>(null);
  const [market, setMarket] = useState<MarketScope>("INDIA");
  const [universe, setUniverse] = useState("india_market_gold_silver");
  const [horizon, setHorizon] = useState("next_day");
  const [activeTab, setActiveTab] = useState<TabId>("radar");
  const [selectedTicker, setSelectedTicker] = useState("GOLDBEES.NS");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    const saved = typeof window !== "undefined" ? window.localStorage.getItem("quant_alpha_theme") : null;
    return saved === "dark" ? "dark" : "light";
  });
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => {
    if (typeof window === "undefined") return true;
    return window.localStorage.getItem("quant_alpha_sidebar_open") !== "0";
  });
  const [showUniverseBar, setShowUniverseBar] = useState<boolean>(() => {
    if (typeof window === "undefined") return true;
    return window.localStorage.getItem("quant_alpha_universe_bar") !== "0";
  });
  const [autoLive, setAutoLive] = useState<boolean>(true);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [cmdQuery, setCmdQuery] = useState("");
  const [marketsStatus, setMarketsStatus] = useState<{
    india?: { is_open: boolean; status_label: string };
    us?: { is_open: boolean; status_label: string };
  }>({});
  const [autotrainActive, setAutotrainActive] = useState<{ running: boolean; job: boolean }>({
    running: false,
    job: false,
  });

  const [scan, setScan] = useState<ScanResponse | null>(null);
  const [scanLoading, setScanLoading] = useState(false);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("quant_alpha_theme", theme);
    } catch {
      /* ignore storage errors */
    }
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem("quant_alpha_sidebar_open", sidebarOpen ? "1" : "0");
    } catch {
      /* ignore storage errors */
    }
  }, [sidebarOpen]);

  useEffect(() => {
    try {
      window.localStorage.setItem("quant_alpha_universe_bar", showUniverseBar ? "1" : "0");
    } catch {
      /* ignore storage errors */
    }
  }, [showUniverseBar]);

  useEffect(() => {
    if (!autoLive) return;
    const timer = window.setInterval(() => {
      api.getMarketsStatus().then((ms) => setMarketsStatus(ms)).catch(() => {});
      api
        .getScan(horizon, universe, false)
        .then((data) => setScan(data))
        .catch(() => {});
    }, 60_000);
    return () => window.clearInterval(timer);
  }, [autoLive, horizon, universe]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdOpen((prev) => !prev);
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setSidebarOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        setCmdOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    api
      .getConfig()
      .then((cfg) => setConfig(cfg))
      .catch((err: Error) => setError(err.message));
    api
      .getMarketsStatus()
      .then((ms) => setMarketsStatus(ms))
      .catch(() => {});
    api
      .getAutotrainStatus()
      .then((st) =>
        setAutotrainActive({
          running: Boolean(st.scheduler?.scheduler_running),
          job: Boolean(st.scheduler?.job_running),
        }),
      )
      .catch(() => {});
  }, []);

  const loadScan = async (refresh = false) => {
    setScanLoading(true);
    setError(null);
    if (refresh) setRefreshNonce((n) => n + 1);
    try {
      const data = await api.getScan(horizon, universe, refresh);
      setScan(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load scan");
    } finally {
      setScanLoading(false);
    }
  };

  useEffect(() => {
    setScan(null);
    loadScan(false);
  }, [horizon, universe]);

  useEffect(() => {
    const tickers = config?.universes?.[universe];
    if (tickers && tickers.length > 0 && !tickers.includes(selectedTicker)) {
      setSelectedTicker(tickers[0]);
    }
  }, [universe, config]);

  const handleMarketChange = (next: MarketScope) => {
    setMarket(next);
    const targetUniverse = MARKET_DEFAULT_UNIVERSE[next];
    if (config?.universes && targetUniverse in config.universes) {
      setUniverse(targetUniverse);
      const firstTicker = config.universes[targetUniverse]?.[0];
      if (firstTicker) setSelectedTicker(firstTicker);
    } else {
      setUniverse(targetUniverse);
    }
  };

  const availableTickers =
    config?.universes[universe] ?? ["GOLDBEES.NS", "SILVERBEES.NS", "RELIANCE.NS", "HAL.NS", "BTC-USD"];
  const activeSession = market === "US" ? marketsStatus.us : marketsStatus.india ?? scan?.market_session ?? config?.market_session;

  const cmdMatches = useMemo(() => {
    const q = cmdQuery.trim().toUpperCase();
    const tabs: Array<{ kind: "tab"; id: TabId; label: string }> = [
      { kind: "tab", id: "radar", label: "Market Radar & Overview" },
      { kind: "tab", id: "deep_dive", label: "Stock Research Terminal" },
      { kind: "tab", id: "predictions", label: "Prediction & Calibration Lab" },
      { kind: "tab", id: "alpha", label: "Alpha Discovery Lab" },
      { kind: "tab", id: "backtest", label: "Strategy & Backtest" },
      { kind: "tab", id: "risk", label: "Portfolio & Tail Risk" },
      { kind: "tab", id: "paper", label: "Paper Trading Desk (Simulated)" },
      { kind: "tab", id: "models", label: "Model Observatory & Registry" },
      { kind: "tab", id: "research", label: "Quantitative Research Library" },
      { kind: "tab", id: "guide", label: "Guide, Fees & Data Health" },
    ];
    const filteredTabs = q ? tabs.filter((t) => t.label.toUpperCase().includes(q)) : tabs;
    const filteredTickers = availableTickers
      .filter((t) => !q || t.toUpperCase().includes(q))
      .slice(0, 10)
      .map((t) => ({ kind: "ticker" as const, ticker: t }));
    return { filteredTabs, filteredTickers };
  }, [cmdQuery, availableTickers]);

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <button
              className="btn btn-sm btn-icon"
              onClick={() => setSidebarOpen((v) => !v)}
              title={sidebarOpen ? "Collapse sidebar (Ctrl/Cmd+B)" : "Expand sidebar (Ctrl/Cmd+B)"}
              aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
              aria-expanded={sidebarOpen}
            >
              {sidebarOpen ? <PanelLeftClose size={16} /> : <PanelLeftOpen size={16} />}
            </button>
            <Activity size={18} color="var(--accent)" />
            <span>QUANT ALPHA</span>
            {activeSession && (
              <span className={`badge ${activeSession.is_open ? "badge-live" : "badge-neut"}`}>
                {activeSession.status_label}
              </span>
            )}
          </div>

          <div className="controls">
            <div className="market-seg" role="group" aria-label="Market Selector">
              {(["INDIA", "US", "CROSS"] as MarketScope[]).map((m) => (
                <button key={m} className={market === m ? "active" : ""} onClick={() => handleMarketChange(m)}>
                  {m === "INDIA" ? "India (NSE/BSE)" : m === "US" ? "US (NYSE/NASDAQ)" : "Cross-Market"}
                </button>
              ))}
            </div>

            <select aria-label="Universe" value={universe} onChange={(e) => setUniverse(e.target.value)}>
              {Object.keys(config?.universes ?? { india_market_gold_silver: [] }).map((u) => (
                <option key={u} value={u}>
                  {u}
                </option>
              ))}
            </select>

            <select aria-label="Horizon" value={horizon} onChange={(e) => setHorizon(e.target.value)}>
              {Object.entries(
                config?.horizons ?? {
                  next_day: { display_name: "Next Day / Tomorrow (1D -> 1D)" },
                  swing: { display_name: "Swing / Short-Term (1D -> 5D)" },
                },
              ).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.display_name}
                </option>
              ))}
            </select>

            <button
              className="btn"
              onClick={() => setActiveTab("models")}
              title="Open Model Observatory & Auto-Retrain Engine"
            >
              <span className={`pulse-dot ${autotrainActive.job ? "amber" : autotrainActive.running ? "" : "muted"}`} />
              <span className="mono">{autotrainActive.job ? "TRAINING" : autotrainActive.running ? "AUTO ON" : "MODELS"}</span>
            </button>

            <button className="btn" onClick={() => setCmdOpen(true)} title="Command Palette (Ctrl/Cmd+K)">
              <Search size={14} /> <span className="mono">⌘K</span>
            </button>

            <button
              className="btn"
              onClick={() => setAutoLive((v) => !v)}
              title="Toggle 60s Live Market Auto-Sync"
            >
              <span className={`badge ${autoLive ? "badge-live" : "badge-neut"}`}>
                {autoLive ? "LIVE 60s" : "PAUSED"}
              </span>
            </button>

            <button
              className="btn"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              title="Toggle Theme"
            >
              {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            </button>

            <button className="btn btn-primary" onClick={() => loadScan(true)} disabled={scanLoading}>
              <RefreshCw size={14} /> {scanLoading ? "Refreshing..." : "Refresh"}
            </button>
          </div>
        </div>
      </header>

      <div className={`app-shell ${sidebarOpen ? "" : "sidebar-closed"}`}>
        <aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`} aria-label="Primary Navigation" aria-hidden={!sidebarOpen}>
          <div>
            <div className="sidebar-group-title">Intelligence</div>
            <button className={`sidebar-item ${activeTab === "radar" ? "active" : ""}`} onClick={() => setActiveTab("radar")}>
              <Compass size={15} /> Market Radar
            </button>
            <button className={`sidebar-item ${activeTab === "deep_dive" ? "active" : ""}`} onClick={() => setActiveTab("deep_dive")}>
              <Microscope size={15} /> Stock Terminal
            </button>
          </div>

          <div>
            <div className="sidebar-group-title">Quantitative Lab</div>
            <button className={`sidebar-item ${activeTab === "predictions" ? "active" : ""}`} onClick={() => setActiveTab("predictions")}>
              <SlidersHorizontal size={15} /> Prediction Lab
            </button>
            <button className={`sidebar-item ${activeTab === "alpha" ? "active" : ""}`} onClick={() => setActiveTab("alpha")}>
              <FlaskConical size={15} /> Alpha Discovery
            </button>
            <button className={`sidebar-item ${activeTab === "backtest" ? "active" : ""}`} onClick={() => setActiveTab("backtest")}>
              <BarChart3 size={15} /> Strategy &amp; Backtest
            </button>
          </div>

          <div>
            <div className="sidebar-group-title">Execution &amp; Risk</div>
            <button className={`sidebar-item ${activeTab === "risk" ? "active" : ""}`} onClick={() => setActiveTab("risk")}>
              <ShieldAlert size={15} /> Portfolio &amp; Risk
            </button>
            <button className={`sidebar-item ${activeTab === "paper" ? "active" : ""}`} onClick={() => setActiveTab("paper")}>
              <Briefcase size={15} /> Paper Trading
            </button>
          </div>

          <div>
            <div className="sidebar-group-title">Governance</div>
            <button className={`sidebar-item ${activeTab === "models" ? "active" : ""}`} onClick={() => setActiveTab("models")}>
              <Cpu size={15} /> Model Observatory
            </button>
            <button className={`sidebar-item ${activeTab === "research" ? "active" : ""}`} onClick={() => setActiveTab("research")}>
              <Library size={15} /> Research Library
            </button>
            <button className={`sidebar-item ${activeTab === "guide" ? "active" : ""}`} onClick={() => setActiveTab("guide")}>
              <BookOpen size={15} /> Data Health &amp; Fees
            </button>
          </div>
        </aside>

        <main className="shell-content">
          {market === "INDIA" && showUniverseBar && (
            <div className="chip-bar" role="group" aria-label="Quick Sector Universes">
              <span className="muted" style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase" }}>
                Quick Universe:
              </span>
              {[
                { id: "india_nifty100_growth", label: "Nifty 100 Growth (120+)" },
                { id: "india_market_gold_silver", label: "Core + Bullion" },
                { id: "india_it_leaders", label: "IT Leaders" },
                { id: "india_bullion_rates", label: "Gold & Silver" },
                { id: "india_banking_fin", label: "Banking & Fin" },
                { id: "india_auto_defense_infra", label: "Auto / Defense / Infra" },
              ]
                .filter((item) => !config?.universes || item.id in config.universes)
                .map((item) => (
                  <button
                    key={item.id}
                    className={`chip-btn ${universe === item.id ? "active" : ""}`}
                    onClick={() => setUniverse(item.id)}
                  >
                    {item.label}
                  </button>
                ))}
              <button
                className="chip-btn chip-dismiss"
                onClick={() => setShowUniverseBar(false)}
                title="Hide Quick Universe bar"
                aria-label="Hide Quick Universe bar"
              >
                <X size={12} />
              </button>
            </div>
          )}
          {market === "INDIA" && !showUniverseBar && (
            <div style={{ marginBottom: "0.5rem" }}>
              <button className="chip-btn" onClick={() => setShowUniverseBar(true)}>
                Show Quick Universes
              </button>
            </div>
          )}
          <ErrorBoundary>
            <Suspense fallback={<div className="empty-state">Loading workspace...</div>}>
            {error && <div className="banner-warn">{error}</div>}

            {activeTab === "radar" && (
              <MarketRadar
                scan={scan}
                loading={scanLoading}
                onSelectTicker={(t) => {
                  setSelectedTicker(t);
                  setActiveTab("deep_dive");
                }}
                onQuickTrade={(t) => {
                  setSelectedTicker(t);
                  setActiveTab("paper");
                }}
              />
            )}

            {activeTab === "deep_dive" && (
              <DeepDiveView
                ticker={selectedTicker}
                universe={universe}
                horizon={horizon}
                availableTickers={availableTickers}
                refreshNonce={refreshNonce}
                onChangeTicker={setSelectedTicker}
                onSendToPaper={(t) => {
                  setSelectedTicker(t);
                  setActiveTab("paper");
                }}
              />
            )}

            {activeTab === "predictions" && (
              <PredictionLabView
                horizon={horizon}
                universe={universe}
                selectedTicker={selectedTicker}
              />
            )}

            {activeTab === "alpha" && <AlphaDiscoveryView horizon={horizon} />}

            {activeTab === "backtest" && <BacktestView horizon={horizon} />}

            {activeTab === "risk" && <PortfolioRiskView horizon={horizon} universe={universe} />}

            {activeTab === "paper" && (
              <PaperDeskView
                horizon={horizon}
                universe={universe}
                availableTickers={availableTickers}
                scanRows={scan?.scan_rows ?? []}
                initialTicker={selectedTicker}
              />
            )}

            {activeTab === "models" && <ModelObservatoryView horizon={horizon} />}

            {activeTab === "research" && <ResearchLibraryView />}

            {activeTab === "guide" && (
              <GuideAuditView horizon={horizon} universe={universe} feeSchedule={config?.fee_schedule ?? {}} />
            )}
            </Suspense>
          </ErrorBoundary>
        </main>
      </div>

      {cmdOpen && (
        <div className="cmd-backdrop" onClick={() => setCmdOpen(false)}>
          <div className="cmd-modal" onClick={(e) => e.stopPropagation()}>
            <input
              autoFocus
              className="cmd-input"
              placeholder="Jump to instrument (e.g. RELIANCE.NS, NVDA) or workspace..."
              value={cmdQuery}
              onChange={(e) => setCmdQuery(e.target.value)}
            />
            <div className="cmd-list">
              {cmdMatches.filteredTickers.map((item) => (
                <button
                  key={item.ticker}
                  className="cmd-item"
                  onClick={() => {
                    setSelectedTicker(item.ticker);
                    setActiveTab("deep_dive");
                    setCmdOpen(false);
                    setCmdQuery("");
                  }}
                >
                  <span className="mono">{item.ticker}</span>
                  <span className="muted">Open Stock Terminal</span>
                </button>
              ))}
              {cmdMatches.filteredTabs.map((t) => (
                <button
                  key={t.id}
                  className="cmd-item"
                  onClick={() => {
                    setActiveTab(t.id);
                    setCmdOpen(false);
                    setCmdQuery("");
                  }}
                >
                  <span>{t.label}</span>
                  <span className="muted">Workspace</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
