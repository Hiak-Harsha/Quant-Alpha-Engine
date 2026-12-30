import { useEffect, useState } from "react";
import { CheckCircle2, RefreshCw, ShieldAlert, UserPlus, Wallet } from "lucide-react";
import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { getChartPalette, useIsDarkTheme } from "../theme";
import type {
  CorrelationResponse,
  OrderPreviewResponse,
  PaperAccount,
  PaperPortfolioResponse,
  ScanRow,
} from "../types";

interface Props {
  horizon: string;
  universe: string;
  availableTickers: string[];
  scanRows: ScanRow[];
  initialTicker: string;
}

export function PaperDeskView({ horizon, universe, availableTickers, scanRows, initialTicker }: Props) {
  const isDark = useIsDarkTheme();
  const pal = getChartPalette(isDark);
  const [accounts, setAccounts] = useState<PaperAccount[]>([]);
  const [accountId, setAccountId] = useState("default_student");
  const [newOwner, setNewOwner] = useState("");
  const [startCap, setStartCap] = useState(100000);

  const [portfolio, setPortfolio] = useState<PaperPortfolioResponse | null>(null);
  const [corr, setCorr] = useState<CorrelationResponse | null>(null);

  const [ordTicker, setOrdTicker] = useState(initialTicker);
  const [ordSide, setOrdSide] = useState<"BUY" | "SELL">("BUY");
  const [ordType, setOrdType] = useState<"MARKET" | "LIMIT" | "STOP" | "BRACKET">("MARKET");
  const [brokerId, setBrokerId] = useState<string>("zerodha");
  const [productType, setProductType] = useState<"CNC" | "MIS">("CNC");
  const [routeToBroker, setRouteToBroker] = useState<boolean>(false);
  const [brokers, setBrokers] = useState<
    Array<{
      broker_id: string;
      display_name: string;
      markets: string[];
      currency: string;
      mis_leverage: number;
      sandbox_configured: boolean;
      mode: string;
      notes: string;
    }>
  >([]);
  const [growwLive, setGrowwLive] = useState<{
    connected: boolean;
    error: string | null;
    margins: Record<string, unknown>;
    holdings: Array<Record<string, unknown>>;
    positions: Array<Record<string, unknown>>;
  } | null>(null);
  const [totpCode, setTotpCode] = useState<string>("");
  const [growwApiKeyInput, setGrowwApiKeyInput] = useState<string>("");
  const [growwTotpSecretInput, setGrowwTotpSecretInput] = useState<string>("");
  const [totpBusy, setTotpBusy] = useState<boolean>(false);
  const [reconBusy, setReconBusy] = useState<boolean>(false);
  const [monitorStatus, setMonitorStatus] = useState<{
    running: boolean;
    account_id: string;
    interval_sec: number;
    ticks: number;
    last_error: string | null;
  } | null>(null);
  const [monitorBusy, setMonitorBusy] = useState<boolean>(false);
  const [riskGuard, setRiskGuard] = useState<{
    triggered: boolean;
    drawdown_pct: number;
    limit_pct: number;
    action: string;
  } | null>(null);
  const [tca, setTca] = useState<{
    order_count: number;
    avg_fee_bps: number;
    total_fees: number;
    total_notional: number;
  } | null>(null);

  async function refreshRiskAndTca(accId: string) {
    try {
      const [rg, tcaRes] = await Promise.all([
        api.getRiskGuard(accId, 2.0),
        api.getExecutionTca(accId),
      ]);
      setRiskGuard(rg);
      setTca(tcaRes);
    } catch {
      /* ignore transient */
    }
  }

  async function refreshMonitorStatus() {
    try {
      const st = await api.getMonitorStatus();
      setMonitorStatus(st);
    } catch {
      /* ignore transient */
    }
  }

  async function handleToggleMonitor() {
    setMonitorBusy(true);
    setErrMsg(null);
    try {
      const st = monitorStatus?.running
        ? await api.stopMonitor()
        : await api.startMonitor(accountId, 15);
      setMonitorStatus(st);
      setStatusMsg(
        st.running
          ? `Background 15s L2 & SL/TP monitor started for '${st.account_id}'.`
          : "Background execution monitor stopped.",
      );
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Monitor toggle failed");
    } finally {
      setMonitorBusy(false);
    }
  }

  useEffect(() => {
    refreshMonitorStatus();
    refreshRiskAndTca(accountId);
  }, [accountId]);
  const [ordLimit, setOrdLimit] = useState<number>(0);
  const [ordStop, setOrdStop] = useState<number>(0);
  const [applySlippage, setApplySlippage] = useState<boolean>(true);
  const [ordQty, setOrdQty] = useState<number>(5);
  const [ordPrice, setOrdPrice] = useState<number>(100);
  const [preview, setPreview] = useState<OrderPreviewResponse | null>(null);

  const activeAcc = accounts.find((a) => a.account_id === accountId);
  const ccy = (activeAcc as { currency?: string } | undefined)?.currency === "USD" || accountId === "us_usd_desk" ? "$" : "₹";

  async function handleReconcileL2() {
    setReconBusy(true);
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.reconcilePaperAccount(accountId);
      setStatusMsg(
        `Reconciled ${res.symbols_checked} symbol(s) — ${res.prices_updated} priced (${res.l2_connected_count} via Groww L2). Equity: ${ccy}${res.equity.toLocaleString(undefined, { maximumFractionDigits: 2 })}`,
      );
      await reloadDesk(accountId);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Live L2 reconciliation failed");
    } finally {
      setReconBusy(false);
    }
  }

  async function handleExchangeGrowwTotp() {
    const clean = totpCode.replace(/\D/g, "").slice(0, 6);
    const cleanSecret = growwTotpSecretInput.trim();
    const cleanApiKey = growwApiKeyInput.trim();
    if (clean.length !== 6 && !cleanSecret) {
      setErrMsg("Enter your 6-digit TOTP code or your TOTP Secret.");
      return;
    }
    setTotpBusy(true);
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.exchangeGrowwTotp({
        ...(clean.length === 6 ? { totp: clean } : {}),
        ...(cleanApiKey ? { api_key: cleanApiKey } : {}),
        ...(cleanSecret ? { totp_secret: cleanSecret } : {}),
      });
      setGrowwLive({
        connected: res.connected,
        error: res.error,
        margins: res.margins,
        holdings: res.holdings,
        positions: res.positions,
      });
      setTotpCode("");
      setGrowwApiKeyInput("");
      setGrowwTotpSecretInput("");
      if (res.connected) {
        setStatusMsg(res.message || "Groww live session connected.");
      } else if (res.error) {
        setErrMsg(`Groww session activated, but profile check returned: ${res.error}`);
      }
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Groww TOTP exchange failed");
    } finally {
      setTotpBusy(false);
    }
  }

  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setOrdTicker(initialTicker);
  }, [initialTicker]);

  useEffect(() => {
    const match = scanRows.find((r) => r.ticker === ordTicker);
    if (match && match.close > 0) {
      setOrdPrice(Number(match.close.toFixed(2)));
      const isCrypto = ordTicker.endsWith("-USD") || ordTicker.endsWith("-USDT");
      setOrdQty(isCrypto ? 0.05 : Math.max(1, Math.floor(10000 / match.close)));
    }
  }, [ordTicker, scanRows]);

  const reloadDesk = async (acc = accountId) => {
    try {
      const [accRes, portRes, corrRes, brokRes, growwRes] = await Promise.all([
        api.listAccounts(),
        api.getPortfolio(acc, horizon, universe),
        api.getCorrelation(),
        api.getPaperBrokers(),
        api.getGrowwLive().catch(() => null),
      ]);
      setAccounts(accRes.accounts);
      setPortfolio(portRes);
      setCorr(corrRes);
      setBrokers(brokRes.brokers ?? []);
      setGrowwLive(growwRes);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed loading paper desk");
    }
  };

  useEffect(() => {
    reloadDesk(accountId);
  }, [accountId, horizon, universe]);

  useEffect(() => {
    if (ordQty > 0 && ordPrice > 0) {
      api
        .previewOrder(
          accountId,
          ordTicker,
          ordSide,
          ordQty,
          ordPrice,
          ordType,
          ordType === "LIMIT" && ordLimit > 0 ? ordLimit : undefined,
          ordType === "STOP" && ordStop > 0 ? ordStop : undefined,
          applySlippage,
          brokerId,
          productType,
        )
        .then(setPreview)
        .catch(() => setPreview(null));
    }
  }, [accountId, ordTicker, ordSide, ordQty, ordPrice, ordType, ordLimit, ordStop, applySlippage, brokerId, productType, portfolio?.cash_balance]);

  const handleCreateOrReset = async () => {
    setErrMsg(null);
    setStatusMsg(null);
    if (newOwner.trim()) {
      const res = await api.createAccount(newOwner.trim(), startCap);
      setAccounts(res.accounts);
      setAccountId(res.account.account_id);
      setNewOwner("");
      setStatusMsg(`Created simulated account '${res.account.owner_name}' with Rs ${startCap.toLocaleString()}.`);
    } else {
      await api.resetAccount(accountId, startCap);
      setStatusMsg(`Reset '${accountId}' back to Rs ${startCap.toLocaleString()}.`);
      await reloadDesk(accountId);
    }
  };

  const handleExecuteOrder = async () => {
    setErrMsg(null);
    setStatusMsg(null);
    setBusy(true);
    try {
      const match = scanRows.find((r) => r.ticker === ordTicker);
      const res = await api.executeOrder({
        account_id: accountId,
        ticker: ordTicker,
        side: ordSide,
        qty: ordQty,
        price: ordPrice,
        horizon,
        stop_loss: match ? match.stop_loss : ordPrice * 0.96,
        take_profit: match ? match.take_profit : ordPrice * 1.06,
        signal_verdict: match ? match.raw_verdict : "",
        signal_ret_pct: match ? match.composite_ret_pct : 0,
        order_type: ordType,
        limit_price: ordType === "LIMIT" && ordLimit > 0 ? ordLimit : undefined,
        stop_price: ordType === "STOP" && ordStop > 0 ? ordStop : undefined,
        apply_slippage: applySlippage,
        broker_id: brokerId,
        product_type: productType,
        route_to_broker: routeToBroker,
      });
      setStatusMsg(res.message);
      await reloadDesk(accountId);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Order rejected");
    } finally {
      setBusy(false);
    }
  };

  const handleQuickSellPosition = async (ticker: string, qty: number, livePrice: number) => {
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.executeOrder({
        account_id: accountId,
        ticker,
        side: "SELL",
        qty,
        price: livePrice,
        horizon,
        stop_loss: 0,
        take_profit: 0,
        signal_verdict: "MANUAL EXIT",
        signal_ret_pct: 0,
      });
      setStatusMsg(res.message);
      await reloadDesk(accountId);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Sell failed");
    }
  };

  return (
    <div>
      <div className="banner-warn" style={{ marginBottom: "0.75rem" }}>
        <strong>SIMULATED PAPER-TRADING ENVIRONMENT ({ccy === "$" ? "US USD" : "INDIA INR"}):</strong> Virtual execution
        only — no live broker connection or real-money orders.
      </div>
      {/* Account & Tester Switcher */}
      <div className="panel" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "0.75rem" }}>
        <div className="controls">
          <Wallet size={17} color="var(--gold)" />
          <select value={accountId} onChange={(e) => setAccountId(e.target.value)}>
            {(accounts.length > 0
              ? accounts
              : [
                  { account_id: "default_student", owner_name: "Student Research Desk" },
                  { account_id: "india_inr_desk", owner_name: "India NSE/BSE Paper Desk (INR)" },
                  { account_id: "us_usd_desk", owner_name: "US NYSE/NASDAQ Paper Desk (USD)" },
                ]
            ).map((a) => (
              <option key={a.account_id} value={a.account_id}>
                {a.owner_name} ({a.account_id})
              </option>
            ))}
          </select>
          <input
            placeholder="Invite tester / new portfolio name"
            value={newOwner}
            onChange={(e) => setNewOwner(e.target.value)}
            style={{ width: "210px" }}
          />
          <input
            type="number"
            min={10000}
            step={10000}
            value={startCap}
            onChange={(e) => setStartCap(Number(e.target.value))}
            style={{ width: "120px" }}
          />
          <button className="btn" onClick={handleCreateOrReset}>
            <UserPlus size={14} /> {newOwner.trim() ? "Create Tester Account" : "Reset Account Cash"}
          </button>
        </div>
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          <button
            className={`btn ${monitorStatus?.running ? "btn-primary" : ""}`}
            disabled={monitorBusy}
            onClick={handleToggleMonitor}
          >
            <RefreshCw size={14} />{" "}
            {monitorBusy
              ? "Updating..."
              : monitorStatus?.running
                ? `Stop Auto-Monitor (${monitorStatus.ticks} ticks)`
                : "Start 15s Auto-Monitor"}
          </button>
          <button className="btn" disabled={reconBusy} onClick={handleReconcileL2}>
            <RefreshCw size={14} /> {reconBusy ? "Reconciling..." : "Reconcile Live L2"}
          </button>
          <button className="btn" onClick={() => reloadDesk(accountId)}>
            <RefreshCw size={14} /> Sync Prices
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className="banner-ok" style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <CheckCircle2 size={17} color="var(--green)" /> {statusMsg}
        </div>
      )}
      {errMsg && (
        <div className="banner-warn" style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <ShieldAlert size={17} color="var(--amber)" /> {errMsg}
        </div>
      )}

      {/* Live Groww Account Profile Status */}
      {brokerId === "groww" && growwLive && (
        <div className={growwLive.connected ? "banner-ok" : "banner-warn"}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.5rem", flexWrap: "wrap" }}>
            <strong>
              Groww Live Profile: {growwLive.connected ? "CONNECTED" : "AUTH / TOKEN CHECK REQUIRED"}
            </strong>
            <span className="badge badge-neut">
              Holdings: {Array.isArray(growwLive.holdings) ? growwLive.holdings.length : 0} | Positions:{" "}
              {Array.isArray(growwLive.positions) ? growwLive.positions.length : 0}
            </span>
          </div>
          {growwLive.error ? (
            <div style={{ fontSize: "0.82rem", marginTop: "0.35rem", display: "flex", flexDirection: "column", gap: "0.5rem" }}>
              <div>
                Groww API returned <strong>{growwLive.error}</strong>. Enter your own Groww credentials below (saved locally to your gitignored <code>.env</code>) to activate a live session:
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                <input
                  type="password"
                  placeholder="Groww API Key / auth-totp (optional if in .env)"
                  value={growwApiKeyInput}
                  onChange={(e) => setGrowwApiKeyInput(e.target.value)}
                  style={{ minWidth: "240px", flex: "1 1 240px" }}
                />
                <input
                  type="text"
                  inputMode="numeric"
                  maxLength={6}
                  placeholder="6-digit TOTP"
                  value={totpCode}
                  onChange={(e) => setTotpCode(e.target.value.replace(/\D/g, "").slice(0, 6))}
                  style={{ width: "130px" }}
                />
                <input
                  type="password"
                  placeholder="or TOTP Secret (auto-refresh)"
                  value={growwTotpSecretInput}
                  onChange={(e) => setGrowwTotpSecretInput(e.target.value)}
                  style={{ minWidth: "200px", flex: "1 1 200px" }}
                />
                <button
                  type="button"
                  className="btn-primary"
                  disabled={totpBusy || (totpCode.length !== 6 && !growwTotpSecretInput.trim())}
                  onClick={handleExchangeGrowwTotp}
                >
                  {totpBusy ? "Connecting..." : "Exchange & Connect"}
                </button>
              </div>
            </div>
          ) : (
            <div style={{ fontSize: "0.82rem", marginTop: "0.3rem" }}>
              Live Groww Margins: {JSON.stringify(growwLive.margins)}
            </div>
          )}
        </div>
      )}

      {/* Daily Risk Kill-Switch & Execution TCA Strip */}
      {(riskGuard || tca) && (
        <div className={riskGuard?.triggered ? "banner-warn" : "panel"} style={{ marginBottom: "0.8rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", gap: "1rem", flexWrap: "wrap", fontSize: "0.82rem" }}>
            <span>
              <strong>Risk Kill-Switch:</strong>{" "}
              <span className={riskGuard?.triggered ? "dn" : "up"}>
                {riskGuard?.action ?? "OK"}
              </span>{" "}
              (DD: {riskGuard ? `${riskGuard.drawdown_pct.toFixed(2)}%` : "0.00%"} / Limit:{" "}
              {riskGuard ? `${riskGuard.limit_pct.toFixed(2)}%` : "-2.00%"})
            </span>
            <span>
              <strong>TCA (Fees &amp; Slippage):</strong>{" "}
              {tca ? `${tca.order_count} order(s) | Avg ${tca.avg_fee_bps.toFixed(2)} bps | Total ${ccy}${tca.total_fees.toFixed(2)}` : "—"}
            </span>
          </div>
        </div>
      )}

      {/* Portfolio KPIs */}
      {portfolio && (
        <div className="kpi-grid">
          <div className="metric-card">
            <div className="metric-label">Total Equity</div>
            <div className="metric-value num">{ccy}{portfolio.total_equity.toLocaleString(undefined, { minimumFractionDigits: 2 })}</div>
            <div className={`metric-sub num ${portfolio.net_return_pct >= 0 ? "up" : "dn"}`}>
              {portfolio.net_return_pct >= 0 ? "+" : ""}
              {portfolio.net_return_pct.toFixed(2)}% vs Start
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Available Cash</div>
            <div className="metric-value num">{ccy}{portfolio.cash_balance.toLocaleString(undefined, { minimumFractionDigits: 2 })}</div>
            <div className="metric-sub muted">Delivery Long-Only Wallet</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Holdings Value</div>
            <div className="metric-value num">{ccy}{portfolio.market_value.toLocaleString(undefined, { minimumFractionDigits: 2 })}</div>
            <div className="metric-sub muted">Invested Cost: {ccy}{portfolio.invested_cost.toLocaleString()}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Unrealized P&amp;L</div>
            <div className={`metric-value num ${portfolio.unrealized_pnl >= 0 ? "up" : "dn"}`}>
              {ccy}{portfolio.unrealized_pnl >= 0 ? "+" : ""}
              {portfolio.unrealized_pnl.toLocaleString(undefined, { minimumFractionDigits: 2 })}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Realized P&amp;L</div>
            <div className={`metric-value num ${portfolio.realized_pnl >= 0 ? "up" : "dn"}`}>
              {ccy}{portfolio.realized_pnl >= 0 ? "+" : ""}
              {portfolio.realized_pnl.toLocaleString(undefined, { minimumFractionDigits: 2 })}
            </div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Real Fees Paid</div>
            <div className="metric-value num warn">{ccy}{portfolio.total_fees_paid.toLocaleString(undefined, { minimumFractionDigits: 2 })}</div>
            <div className="metric-sub muted">STT + Stamp + NSE + GST + DP</div>
          </div>
        </div>
      )}

      <div className="grid-2">
        {/* Left: Real-World Order Ticket */}
        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title">Simulated Order Ticket ({brokers.find((b) => b.broker_id === brokerId)?.display_name ?? (ccy === "$" ? "US Fees" : "Indian Delivery Fees")})</h3>
            <div className="controls">
              <select aria-label="Broker" value={brokerId} onChange={(e) => setBrokerId(e.target.value)}>
                {(brokers.length > 0
                  ? brokers
                  : [
                      { broker_id: "zerodha", display_name: "Zerodha Kite (India)" },
                      { broker_id: "upstox", display_name: "Upstox (India)" },
                      { broker_id: "angelone", display_name: "Angel One (India)" },
                      { broker_id: "alpaca", display_name: "Alpaca (US Paper)" },
                      { broker_id: "ibkr", display_name: "Interactive Brokers" },
                      { broker_id: "simulated", display_name: "Quant Alpha Simulator" },
                    ]
                ).map((b) => (
                  <option key={b.broker_id} value={b.broker_id}>
                    {b.display_name}
                  </option>
                ))}
              </select>
              <select aria-label="Product Type" value={productType} onChange={(e) => setProductType(e.target.value as "CNC" | "MIS")}>
                <option value="CNC">CNC (Delivery)</option>
                <option value="MIS">MIS (Intraday)</option>
              </select>
              <select value={ordType} onChange={(e) => setOrdType(e.target.value as "MARKET" | "LIMIT" | "STOP" | "BRACKET")}>
                <option value="MARKET">MARKET</option>
                <option value="LIMIT">LIMIT</option>
                <option value="STOP">STOP</option>
                <option value="BRACKET">BRACKET (SL+TP)</option>
              </select>
              {ordType === "LIMIT" && (
                <input
                  type="number"
                  step="0.05"
                  placeholder="Limit Price"
                  value={ordLimit || ""}
                  onChange={(e) => setOrdLimit(Number(e.target.value))}
                  style={{ width: "110px" }}
                />
              )}
              {ordType === "STOP" && (
                <input
                  type="number"
                  step="0.05"
                  placeholder="Stop Price"
                  value={ordStop || ""}
                  onChange={(e) => setOrdStop(Number(e.target.value))}
                  style={{ width: "110px" }}
                />
              )}
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.78rem" }}>
                <input type="checkbox" checked={applySlippage} onChange={(e) => setApplySlippage(e.target.checked)} />
                Spread/Slippage
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.78rem" }} title="Route order to live/paper broker REST API when keys are set in .env">
                <input
                  type="checkbox"
                  checked={routeToBroker}
                  onChange={(e) => setRouteToBroker(e.target.checked)}
                />
                Broker API Route
              </label>
            </div>
          </div>
          <div className="controls" style={{ marginBottom: "0.75rem" }}>
            <select value={ordTicker} onChange={(e) => setOrdTicker(e.target.value)} style={{ flex: 1 }}>
              {availableTickers.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
            <button
              className={`btn ${ordSide === "BUY" ? "btn-primary" : ""}`}
              onClick={() => setOrdSide("BUY")}
            >
              BUY
            </button>
            <button
              className={`btn ${ordSide === "SELL" ? "btn-primary" : ""}`}
              style={ordSide === "SELL" ? { background: "var(--red)", borderColor: "var(--red)", color: "var(--accent-text)" } : undefined}
              onClick={() => setOrdSide("SELL")}
            >
              SELL
            </button>
          </div>

          <div className="grid-2" style={{ marginBottom: "0.75rem" }}>
            <div>
              <div className="metric-label">Quantity</div>
              <input
                type="number"
                min={0.001}
                step={ordTicker.endsWith("-USD") ? 0.01 : 1}
                value={ordQty}
                onChange={(e) => setOrdQty(Math.max(0, Number(e.target.value)))}
                style={{ width: "100%" }}
              />
            </div>
            <div>
              <div className="metric-label">Execution Price</div>
              <input
                type="number"
                min={0.01}
                step={0.1}
                value={ordPrice}
                onChange={(e) => setOrdPrice(Math.max(0, Number(e.target.value)))}
                style={{ width: "100%" }}
              />
            </div>
          </div>

          {preview && (
            <div className={preview.valid ? "why-card" : "banner-warn"} style={{ marginBottom: "0.75rem" }}>
              {preview.valid ? (
                <div style={{ fontSize: "0.83rem", lineHeight: 1.55 }}>
                  <strong>Order Value:</strong> {ccy}{preview.notional.toLocaleString(undefined, { minimumFractionDigits: 2 })} |{" "}
                  <strong>Total Broker Charges:</strong> {ccy}{preview.fees.total_fee.toFixed(2)} ({preview.fees.fee_bps.toFixed(1)} bps)
                  <br />
                  <span className="muted">
                    STT: {preview.fees.stt.toFixed(2)} | Stamp: {preview.fees.stamp_duty.toFixed(2)} | NSE+SEBI:{" "}
                    {preview.fees.exchange_sebi.toFixed(2)} | GST: {preview.fees.gst.toFixed(2)} | DP Sell:{" "}
                    {preview.fees.dp_charge.toFixed(2)}
                  </span>
                  <br />
                  <strong style={{ color: "var(--gold)" }}>Min Breakeven Move (Buy+Sell): +{preview.breakeven_move_pct.toFixed(3)}%</strong>
                </div>
              ) : (
                <div style={{ fontSize: "0.84rem" }}>{preview.reason}</div>
              )}
            </div>
          )}

          <button
            className="btn btn-primary"
            style={{ width: "100%", justifyContent: "center", padding: "0.6rem" }}
            disabled={!preview?.valid || busy}
            onClick={handleExecuteOrder}
          >
            {busy ? "Executing..." : `Execute Virtual ${ordSide} (${ordTicker})`}
          </button>

          {/* Open Virtual Positions */}
          <h4 style={{ marginTop: "1rem", marginBottom: "0.5rem", fontSize: "0.88rem" }}>Open Virtual Holdings</h4>
          {portfolio && portfolio.positions.length > 0 ? (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Ticker</th>
                    <th>Qty</th>
                    <th>Avg</th>
                    <th>LTP</th>
                    <th>P&amp;L</th>
                    <th>Ret %</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {portfolio.positions.map((pos) => (
                    <tr key={pos.Ticker}>
                      <td style={{ fontWeight: 700 }}>{pos.Ticker}</td>
                      <td className="num">{pos.Qty}</td>
                      <td className="num">{pos["Avg Buy"].toFixed(2)}</td>
                      <td className="num">{pos["Live Price"].toFixed(2)}</td>
                      <td className={`num ${pos["Unrealized P&L"] >= 0 ? "up" : "dn"}`}>
                        {pos["Unrealized P&L"] >= 0 ? "+" : ""}
                        {pos["Unrealized P&L"].toFixed(2)}
                      </td>
                      <td className={`num ${pos["Return %"] >= 0 ? "up" : "dn"}`}>
                        {pos["Return %"] >= 0 ? "+" : ""}
                        {pos["Return %"].toFixed(2)}%
                      </td>
                      <td>
                        <button
                          className="btn"
                          onClick={() => handleQuickSellPosition(pos.Ticker, pos.Qty, pos["Live Price"])}
                        >
                          Sell All
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="muted" style={{ fontSize: "0.83rem" }}>
              No open holdings in this account yet.
            </div>
          )}
        </div>

        {/* Right: Daily Prediction vs Market Correlation Tracker */}
        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title">Daily Prediction vs. Market Variation Correlation</h3>
          </div>
          <div className="controls" style={{ marginBottom: "0.8rem" }}>
            <button
              className="btn btn-primary"
              onClick={async () => {
                const res = await api.logSignals(horizon, universe);
                setStatusMsg(`Logged/verified ${res.count} zero-leakage closed-bar forecasts.`);
                await reloadDesk(accountId);
              }}
            >
              Log Closed-Bar Signals Today
            </button>
            <button
              className="btn"
              onClick={async () => {
                const res = await api.evaluateSignals();
                setStatusMsg(
                  `Evaluated ${res.checked_open} open signals -> ${res.newly_matured} newly matured, ${res.still_open} pending maturity.`,
                );
                await reloadDesk(accountId);
              }}
            >
              Grade Matured Signals vs. Market
            </button>
          </div>

          {corr && (
            <>
              <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))" }}>
                <div className="metric-card">
                  <div className="metric-label">Matured</div>
                  <div className="metric-value num">{corr.n_matured}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Pearson r</div>
                  <div className="metric-value num">{corr.pearson_r ?? "Pending"}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Spearman IC</div>
                  <div className="metric-value num">{corr.spearman_ic ?? "Pending"}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Hit vs Long %</div>
                  <div className="metric-value num">{corr.hit_rate_pct !== null ? `${corr.hit_rate_pct}%` : "Pending"}</div>
                  {corr.always_long_pct !== null && (
                    <div className="metric-sub muted">Base: {corr.always_long_pct}%</div>
                  )}
                </div>
              </div>

              {corr.points.length >= 2 ? (
                <div style={{ width: "100%", height: "260px" }}>
                  <ResponsiveContainer>
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke={pal.grid} />
                      <XAxis type="number" dataKey="composite_expected_ret_pct" name="Predicted %" tickFormatter={(v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`} tick={{ fill: pal.tick, fontSize: 11 }} />
                      <YAxis type="number" dataKey="actual_asset_ret_pct" name="Actual %" tickFormatter={(v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`} tick={{ fill: pal.tick, fontSize: 11 }} />
                      <ReferenceLine x={0} stroke={pal.refLine} />
                      <ReferenceLine y={0} stroke={pal.refLine} />
                      <Tooltip
                        contentStyle={{ backgroundColor: pal.tooltipBg, border: `1px solid ${pal.tooltipBorder}`, color: pal.tooltipText, borderRadius: 8 }}
                        itemStyle={{ color: pal.tooltipText }}
                        labelStyle={{ color: pal.tooltipText, fontWeight: 600 }}
                        formatter={(val: number, name: string) => [`${Number(val) >= 0 ? "+" : ""}${Number(val).toFixed(2)}%`, name]}
                        cursor={{ strokeDasharray: "3 3", stroke: pal.refLine }}
                      />
                      <Scatter name="Settled Predictions" data={corr.points} fill={pal.accent} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="why-card">
                  <div className="why-title">How Forward Accuracy Tracking Works</div>
                  <div className="why-body">
                    Click <strong>Log Closed-Bar Signals Today</strong> to snapshot model predictions into SQLite. After the market horizon completes (1 day for Next-Day, 5 days for Swing), click <strong>Grade Matured Signals vs. Market</strong> to verify real Pearson correlation &amp; hit rate edge.
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {/* Simulated Order Blotter */}
      {portfolio && portfolio.orders.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <h3 className="panel-title">Virtual Order Blotter &amp; Broker Fee Audit</h3>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Time (UTC)</th>
                  <th>Ticker</th>
                  <th>Side</th>
                  <th>Qty</th>
                  <th>Fill Price</th>
                  <th>Notional</th>
                  <th>Total Fee</th>
                  <th>Realized P&amp;L</th>
                  <th>Entry Signal</th>
                </tr>
              </thead>
              <tbody>
                {portfolio.orders.map((o) => (
                  <tr key={o.id}>
                    <td className="num muted">{o.timestamp_utc}</td>
                    <td style={{ fontWeight: 700 }}>{o.ticker}</td>
                    <td>
                      <span className={`badge ${o.side === "BUY" ? "badge-bull" : "badge-bear"}`}>{o.side}</span>
                    </td>
                    <td className="num">{o.qty}</td>
                    <td className="num">{o.fill_price.toFixed(2)}</td>
                    <td className="num">{o.notional.toLocaleString(undefined, { minimumFractionDigits: 2 })}</td>
                    <td className="num warn">{o.total_fee.toFixed(2)}</td>
                    <td className={`num ${o.realized_pnl >= 0 ? "up" : "dn"}`}>
                      {o.realized_pnl !== 0 ? `${o.realized_pnl >= 0 ? "+" : ""}${o.realized_pnl.toFixed(2)}` : "-"}
                    </td>
                    <td className="muted">{o.signal_verdict}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
