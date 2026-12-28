import type {
  AssetDetailResponse,
  BacktestResponse,
  ConfigResponse,
  CorrelationResponse,
  OrderPreviewResponse,
  PaperAccount,
  PaperPortfolioResponse,
  ScanResponse,
} from "./types";

const _IN_FLIGHT = new Map<string, Promise<unknown>>();
const _RESP_CACHE = new Map<string, { ts: number; data: unknown }>();
const CACHE_TTL_MS = 15_000;

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const isGet = !init || !init.method || init.method.toUpperCase() === "GET";
  const bypassCache = url.includes("refresh=true");
  if (isGet && !bypassCache) {
    const hit = _RESP_CACHE.get(url);
    if (hit && Date.now() - hit.ts < CACHE_TTL_MS) {
      return hit.data as T;
    }
    const inflight = _IN_FLIGHT.get(url);
    if (inflight) {
      return inflight as Promise<T>;
    }
  }

  const work = (async () => {
    const res = await fetch(url, init);
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`;
      try {
        const body = (await res.json()) as { detail?: string };
        if (body.detail) msg = body.detail;
      } catch {
        /* keep status text */
      }
      throw new Error(msg);
    }
    const data = (await res.json()) as T;
    if (isGet) {
      _RESP_CACHE.set(url, { ts: Date.now(), data });
    } else {
      _RESP_CACHE.clear();
    }
    return data;
  })();

  if (isGet) {
    _IN_FLIGHT.set(url, work);
    try {
      return await work;
    } finally {
      _IN_FLIGHT.delete(url);
    }
  }
  return work;
}

export const api = {
  getConfig: () => reqJson<ConfigResponse>("/api/config"),
  getScan: (horizon: string, universe: string, refresh = false) =>
    reqJson<ScanResponse>(
      `/api/scan?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}&refresh=${refresh}`,
    ),
  getAssetDetail: (ticker: string, horizon: string, universe: string, capital = 100000) =>
    reqJson<AssetDetailResponse>(
      `/api/asset/${encodeURIComponent(ticker)}?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}&capital=${capital}`,
    ),
  getAssetHorizons: (ticker: string, universe: string) =>
    reqJson<{ ticker: string; rows: Array<Record<string, string | number | null>> }>(
      `/api/asset/${encodeURIComponent(ticker)}/horizons?universe=${encodeURIComponent(universe)}`,
    ),
  getBacktest: (horizon: string) =>
    reqJson<BacktestResponse>(`/api/backtest?horizon=${encodeURIComponent(horizon)}`),
  getFeedsAudit: (horizon: string, universe: string) =>
    reqJson<{ audit: Array<Record<string, string | number | null>>; news: Array<Record<string, string | number | null>> }>(
      `/api/feeds/audit?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}`,
    ),
  listAccounts: () => reqJson<{ accounts: PaperAccount[] }>("/api/paper/accounts"),
  createAccount: (owner_name: string, starting_cash: number) =>
    reqJson<{ account: PaperAccount; accounts: PaperAccount[] }>("/api/paper/accounts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ owner_name, starting_cash }),
    }),
  resetAccount: (account_id: string, starting_cash: number) =>
    reqJson<{ account: PaperAccount }>(
      `/api/paper/accounts/${encodeURIComponent(account_id)}/reset?starting_cash=${starting_cash}`,
      { method: "POST" },
    ),
  getPortfolio: (account_id: string, horizon: string, universe: string) =>
    reqJson<PaperPortfolioResponse>(
      `/api/paper/portfolio?account_id=${encodeURIComponent(account_id)}&horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}`,
    ),
  previewOrder: (
    account_id: string,
    ticker: string,
    side: string,
    qty: number,
    price: number,
    order_type = "MARKET",
    limit_price?: number,
    stop_price?: number,
    apply_slippage = false,
    broker_id = "zerodha",
    product_type = "CNC",
  ) =>
    reqJson<OrderPreviewResponse>("/api/paper/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        account_id,
        ticker,
        side,
        qty,
        price,
        order_type,
        limit_price,
        stop_price,
        apply_slippage,
        broker_id,
        product_type,
      }),
    }),
  executeOrder: (payload: {
    account_id: string;
    ticker: string;
    side: string;
    qty: number;
    price: number;
    horizon: string;
    stop_loss: number;
    take_profit: number;
    signal_verdict: string;
    signal_ret_pct: number;
    order_type?: string;
    limit_price?: number;
    stop_price?: number;
    apply_slippage?: boolean;
    broker_id?: string;
    product_type?: string;
    route_to_broker?: boolean;
  }) =>
    reqJson<{ ok: boolean; message: string }>("/api/paper/order", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getPaperBrokers: () =>
    reqJson<{
      brokers: Array<{
        broker_id: string;
        display_name: string;
        markets: string[];
        currency: string;
        mis_leverage: number;
        sandbox_configured: boolean;
        mode: string;
        env_keys: string[];
        notes: string;
      }>;
    }>("/api/v1/paper/brokers"),
  getGrowwLive: () =>
    reqJson<{
      connected: boolean;
      error: string | null;
      margins: Record<string, unknown>;
      holdings: Array<Record<string, unknown>>;
      positions: Array<Record<string, unknown>>;
    }>("/api/v1/paper/groww/live"),
  exchangeGrowwTotp: (payload: { totp?: string; api_key?: string; totp_secret?: string }) =>
    reqJson<{
      connected: boolean;
      error: string | null;
      margins: Record<string, unknown>;
      holdings: Array<Record<string, unknown>>;
      positions: Array<Record<string, unknown>>;
      message?: string;
    }>("/api/v1/paper/groww/exchange-totp", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getMarketL2: (ticker: string) =>
    reqJson<{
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
    }>(`/api/v1/market/l2/${encodeURIComponent(ticker)}`),
  reconcilePaperAccount: (accountId: string) =>
    reqJson<{
      account_id: string;
      symbols_checked: number;
      prices_updated: number;
      l2_connected_count: number;
      positions_count: number;
      equity: number;
      cash: number;
      unrealized_pnl: number;
      realized_pnl: number;
    }>(`/api/v1/paper/reconcile?account_id=${encodeURIComponent(accountId)}`, {
      method: "POST",
    }),
  getMarketL2History: (ticker: string, limit = 12) =>
    reqJson<{
      ticker: string;
      snapshots: Array<{
        id: number;
        ts: number;
        last_price: number;
        mid_price: number;
        micro_price: number;
        spread_bps: number;
        obi_l1: number;
        obi_l5: number;
      }>;
    }>(`/api/v1/market/l2/${encodeURIComponent(ticker)}/history?limit=${limit}`),
  getIndiaDerivatives: (symbol = "NIFTY") =>
    reqJson<{
      symbol: string;
      available: boolean;
      error?: string;
      underlying_value?: number;
      pcr_oi?: number;
      pcr_volume?: number;
      max_pain_strike?: number;
      atm_iv_skew?: number;
      total_call_oi?: number;
      total_put_oi?: number;
    }>(`/api/v1/india/derivatives?symbol=${encodeURIComponent(symbol)}`),
  getIndiaFiiDii: () =>
    reqJson<{
      available: boolean;
      rows: Array<Record<string, unknown>>;
      error?: string;
    }>("/api/v1/india/fii-dii"),
  getMonitorStatus: () =>
    reqJson<{
      running: boolean;
      account_id: string;
      interval_sec: number;
      ticks: number;
      last_error: string | null;
      last_result: Record<string, unknown> | null;
    }>("/api/v1/paper/monitor/status"),
  startMonitor: (accountId: string, intervalSec = 15) =>
    reqJson<{
      running: boolean;
      account_id: string;
      interval_sec: number;
      ticks: number;
      last_error: string | null;
      last_result: Record<string, unknown> | null;
    }>(
      `/api/v1/paper/monitor/start?account_id=${encodeURIComponent(accountId)}&interval_sec=${intervalSec}`,
      { method: "POST" },
    ),
  stopMonitor: () =>
    reqJson<{
      running: boolean;
      account_id: string;
      interval_sec: number;
      ticks: number;
      last_error: string | null;
      last_result: Record<string, unknown> | null;
    }>("/api/v1/paper/monitor/stop", { method: "POST" }),
  getRiskGuard: (accountId: string, maxDdPct = 2.0) =>
    reqJson<{
      triggered: boolean;
      drawdown_pct: number;
      limit_pct: number;
      starting_cash: number;
      total_equity: number;
      action: string;
    }>(
      `/api/v1/paper/risk-guard?account_id=${encodeURIComponent(accountId)}&max_dd_pct=${maxDdPct}`,
    ),
  getExecutionTca: (accountId: string) =>
    reqJson<{
      order_count: number;
      avg_fee_bps: number;
      total_fees: number;
      total_notional: number;
      orders: Array<{
        ticker: string;
        side: string;
        qty: number;
        fill_price: number;
        notional: number;
        fee: number;
        fee_bps: number;
      }>;
    }>(`/api/v1/paper/tca?account_id=${encodeURIComponent(accountId)}`),
  getQuoteConsensus: (ticker: string) =>
    reqJson<{
      ticker: string;
      consensus_price: number;
      sources_used: string[];
      source_prices: Record<string, number>;
      source_spread_bps: number;
      verified: boolean;
    }>(`/api/v1/market/quote-consensus/${encodeURIComponent(ticker)}`),
  getOpeningGap: (ticker: string) =>
    reqJson<{
      ticker: string;
      available: boolean;
      error?: string;
      last_close?: number;
      predicted_open?: number;
      predicted_gap_pct?: number;
      gap_band_low_open?: number;
      gap_band_high_open?: number;
      direction?: string;
      oos_direction_acc_pct?: number;
      oos_mae_pct?: number;
    }>(`/api/v1/predict/opening-gap/${encodeURIComponent(ticker)}`),
  logSignals: (horizon: string, universe: string) =>
    reqJson<{ count: number }>(
      `/api/paper/log-signals?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}`,
      { method: "POST" },
    ),
  evaluateSignals: () =>
    reqJson<{ checked_open: number; newly_matured: number; still_open: number }>("/api/paper/evaluate", {
      method: "POST",
    }),
  getCorrelation: () => reqJson<CorrelationResponse>("/api/paper/correlation"),
  getMarketsStatus: () =>
    reqJson<{
      india: { market: string; local_time: string; currency_symbol: string; is_open: boolean; status_label: string };
      us: { market: string; local_time: string; currency_symbol: string; is_open: boolean; status_label: string };
    }>("/api/v1/markets/status"),
  getModelsRegistry: (horizon?: string) =>
    reqJson<{
      entries: Array<Record<string, unknown>>;
      active_bundles: Array<Record<string, unknown>>;
    }>(`/api/v1/models/registry${horizon ? `?horizon=${encodeURIComponent(horizon)}` : ""}`),
  getFactorsRegistry: (horizon: string) =>
    reqJson<{
      horizon: string;
      factors: Array<{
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
      }>;
      shap_top: Array<{ feature: string; mean_abs_shap: number }>;
      note?: string;
    }>(`/api/v1/factors/registry?horizon=${encodeURIComponent(horizon)}`),
  getPortfolioRisk: (horizon: string, universe: string) =>
    reqJson<{
      tickers: string[];
      correlation: Array<Record<string, string | number>>;
      risk_metrics: Array<{
        ticker: string;
        ann_vol_pct: number;
        var_95_pct: number;
        cvar_95_pct: number;
        max_dd_126d_pct: number;
      }>;
    }>(`/api/v1/portfolio/risk?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}`),
  getPredictionsLab: (horizon: string) =>
    reqJson<{
      horizon: string;
      oof_metrics: Array<Record<string, string | number>>;
      holdout_metrics: Array<Record<string, string | number>>;
      calibration_curve: Array<{ bin: string; mean_pred_prob: number; actual_freq: number; count: number }>;
    }>(`/api/v1/predictions/lab?horizon=${encodeURIComponent(horizon)}`),
  getResearchLibrary: () =>
    reqJson<{
      papers: Array<{
        id: string;
        title: string;
        authors: string;
        year: number;
        venue: string;
        type: string;
        relevance: string;
        status: string;
        summary: string;
      }>;
    }>("/api/v1/research/library"),
  getAutotrainStatus: (horizon?: string) =>
    reqJson<{
      scheduler: {
        scheduler_running: boolean;
        job_running: boolean;
        horizons: string[];
        universe: string;
        interval_hours: number;
        tune?: boolean;
        n_trials?: number;
        cycles: number;
        last_error: string | null;
        last_result: Record<string, unknown> | null;
      };
      events: Array<{
        id: number;
        ts: number;
        horizon: string;
        verdict: string;
        promoted: number;
        ic_delta: number;
        sharpe_delta: number;
        alpha_delta_pct: number;
        reasons: string;
      }>;
    }>(`/api/v1/models/autotrain/status${horizon ? `?horizon=${encodeURIComponent(horizon)}` : ""}`),
  runAutotrain: (horizon: string, universe: string, tune = true, nTrials = 12) =>
    reqJson<{ started: boolean; reason?: string; horizon?: string; universe?: string }>(
      `/api/v1/models/autotrain/run?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}&tune=${tune}&n_trials=${nTrials}`,
      { method: "POST" },
    ),
  startAutotrainSchedule: (universe: string, intervalHours = 168, tune = true, nTrials = 12) =>
    reqJson<{ scheduler_running: boolean }>(
      `/api/v1/models/autotrain/schedule/start?interval_hours=${intervalHours}&universe=${encodeURIComponent(universe)}&tune=${tune}&n_trials=${nTrials}`,
      { method: "POST" },
    ),
  stopAutotrainSchedule: () =>
    reqJson<{ scheduler_running: boolean }>("/api/v1/models/autotrain/schedule/stop", { method: "POST" }),
  getPitStoreStatus: () =>
    reqJson<{
      db_path: string;
      ohlcv_rows: number;
      ohlcv_tickers: number;
      ohlcv_sources: string[];
      date_min: string | null;
      date_max: string | null;
      delivery_rows: number;
      delivery_latest_date: string | null;
      membership_rows: number;
      membership_universes: number;
    }>("/api/v1/data/pit/status"),
  getAlertsStatus: (limit = 25) =>
    reqJson<{
      channels: { telegram_configured: boolean; discord_configured: boolean };
      events: Array<{
        id: number;
        ts: number;
        event_type: string;
        title: string;
        message: string;
        delivered_to: string;
      }>;
    }>(`/api/v1/alerts/status?limit=${limit}`),
  getDiscoveredFactors: (horizon?: string, limit = 50) =>
    reqJson<{
      factors: Array<{
        id: number;
        ts: number;
        horizon: string;
        name: string;
        formula: string;
        mean_ic: number;
        ic_std: number;
        ic_ir: number;
        sign_consistency_pct: number;
        turnover_proxy: number;
        n_periods: number;
        accepted: number;
        reason: string;
      }>;
    }>(`/api/v1/factors/discovered?limit=${limit}${horizon ? `&horizon=${encodeURIComponent(horizon)}` : ""}`),
  runFactorDiscovery: (horizon: string, universe: string) =>
    reqJson<{
      horizon: string;
      evaluated: number;
      accepted: number;
      factors: Array<{
        name: string;
        formula: string;
        mean_ic: number;
        ic_ir: number;
        sign_consistency_pct: number;
        turnover_proxy: number;
        n_periods: number;
        accepted: boolean;
        reason: string;
      }>;
    }>(
      `/api/v1/factors/discover?horizon=${encodeURIComponent(horizon)}&universe=${encodeURIComponent(universe)}`,
      { method: "POST" },
    ),
};
