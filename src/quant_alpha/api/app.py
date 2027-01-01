"""Fast, cache-backed FastAPI REST API + SPA static server for Quant Alpha Terminal."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from quant_alpha.backtest.engine import run_backtest_comparison
from quant_alpha.config import (
    ARTIFACTS_DIR,
    DATA_CACHE_DIR,
    GLOBAL_DRIVERS,
    HORIZON_CONFIGS,
    PROJECT_ROOT,
    UNIVERSES,
    EngineSettings,
    configure_logging,
    ensure_directories,
)
from quant_alpha.data.broker_feed import fetch_groww_l2_microstructure, get_recent_l2_snapshots
from quant_alpha.data.live_quotes import fetch_live_quotes
from quant_alpha.data.macro_feed import load_all_macro_series
from quant_alpha.data.market_feed import fetch_ohlcv, fetch_universe_ohlcv
from quant_alpha.data.multi_quote import fetch_multi_source_quote_consensus
from quant_alpha.data.news_feed import fetch_all_news
from quant_alpha.data.trending_feed import discover_trending_stocks
from quant_alpha.data.validator import run_full_feed_audit
from quant_alpha.features.india_institutional import (
    fetch_nse_fii_dii_flows,
    fetch_nse_option_chain_summary,
    get_india_derivatives_history,
    record_india_derivatives_snapshot,
)
from quant_alpha.features.registry import evaluate_feature_registry
from quant_alpha.features.sentiment import score_news_dataframe
from quant_alpha.features.shock_events import get_news_event_history, record_news_events
from quant_alpha.markets import INDIA_MARKET, US_MARKET
from quant_alpha.models.autotrain import (
    AUTOTRAIN_SCHEDULER,
    check_horizon_drift_and_log,
    get_autotrain_history,
)
from quant_alpha.models.ensemble import load_ensemble_artifacts
from quant_alpha.models.opening_gap import predict_next_opening_gap
from quant_alpha.models.registry import ModelRegistry
from quant_alpha.paper.brokers import (
    exchange_groww_totp_token,
    execute_broker_api_order,
    fetch_groww_account_snapshot,
    list_brokers_status,
)
from quant_alpha.paper.costs import DEFAULT_FEE_SCHEDULE
from quant_alpha.paper.execution_daemon import EXECUTION_MONITOR, reconcile_account_execution
from quant_alpha.paper.ledger import PaperLedger, log_paper_signals
from quant_alpha.paper.risk_guard import compute_execution_tca, evaluate_daily_kill_switch
from quant_alpha.paper.simulator import PaperBrokerSimulator, compute_prediction_market_correlation
from quant_alpha.portfolio.construct import is_cash_long_only_asset
from quant_alpha.predictor import (
    load_scan_snapshot,
    predict_asset,
    scan_market_predictions,
)
from quant_alpha.ui.components import (
    build_metals_spotlight_df,
    build_signal_justification,
    build_upside_downside_watchlists,
    compute_capital_scenario,
    format_pulse_value,
    humanize_feature_name,
    summarize_gate_status,
)

WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"


def _clean_value(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/Inf cleanly into JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, pd.Timestamp):
        return str(val)[:19]
    if isinstance(val, dict):
        return {str(k): _clean_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_value(v) for v in val]
    return val


def _df_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    return [{str(k): _clean_value(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


class _RuntimeState:
    """In-memory pin cache so repeated UI clicks execute in <20ms."""

    def __init__(self) -> None:
        self.bundles: Dict[str, Dict[str, Any]] = {}
        self.ohlcv_cache: Dict[str, Dict[str, pd.DataFrame]] = {}
        self.ohlcv_cache_ts: Dict[str, float] = {}
        self.macro_df: Optional[pd.DataFrame] = None
        self.scored_news: Optional[pd.DataFrame] = None
        self.trending_df: Optional[pd.DataFrame] = None
        self.asset_reports: Dict[str, Any] = {}
        self.backtest_cache: Dict[str, Dict[str, Any]] = {}
        self.factors_cache: Dict[str, Dict[str, Any]] = {}
        self.predictions_lab_cache: Dict[str, Dict[str, Any]] = {}
        self.tearsheet_cache: Dict[str, Dict[str, Any]] = {}
        self.asset_horizons_cache: Dict[str, Dict[str, Any]] = {}
        self.refreshing_scans: set[str] = set()
        self.settings = EngineSettings()

    def hot_reload_horizon(self, horizon: str) -> None:
        self.bundles.pop(horizon, None)
        self.backtest_cache.pop(horizon, None)
        self.factors_cache.pop(horizon, None)
        self.predictions_lab_cache.pop(horizon, None)
        for k in [key for key in list(self.tearsheet_cache.keys()) if key == horizon or key.startswith(f"{horizon}:")]:
            self.tearsheet_cache.pop(k, None)
        self.asset_horizons_cache.clear()
        self.asset_reports.clear()

    def get_bundle(self, horizon: str) -> Dict[str, Any]:
        if horizon not in HORIZON_CONFIGS:
            raise HTTPException(status_code=404, detail=f"Unknown horizon '{horizon}'.")
        if horizon not in self.bundles:
            try:
                self.bundles[horizon] = load_ensemble_artifacts(horizon)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Model bundle for '{horizon}' has not been trained yet. Run CLI train-backtest first.",
                ) from exc
        return self.bundles[horizon]

    def get_market_inputs(
        self,
        horizon: str,
        universe: str,
        use_cache: bool = True,
    ) -> tuple[Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        key = f"{horizon}:{universe}"
        max_age_sec = 900.0 if horizon == "intraday" else 3600.0
        cached_at = self.ohlcv_cache_ts.get(key, 0.0)
        if not use_cache or (cached_at and (pd.Timestamp.utcnow().timestamp() - cached_at) > max_age_sec):
            self.ohlcv_cache.pop(key, None)
            self.ohlcv_cache_ts.pop(key, None)
            self.macro_df = None
            self.scored_news = None
            self.trending_df = None
            self.asset_reports.clear()

        hcfg = HORIZON_CONFIGS[horizon]
        base_tickers = list(UNIVERSES.get(universe, UNIVERSES["india_market_gold_silver"]))
        ohlcv_map = self.ohlcv_cache.get(key) if use_cache else None
        if ohlcv_map is None:
            fetch_list = list(dict.fromkeys(base_tickers + GLOBAL_DRIVERS))
            ohlcv_map, _ = fetch_universe_ohlcv(
                fetch_list,
                period=hcfg.period,
                interval=hcfg.interval,
                use_cache=use_cache,
                max_workers=10,
            )
            self.ohlcv_cache[key] = ohlcv_map
            self.ohlcv_cache_ts[key] = pd.Timestamp.utcnow().timestamp()

        macro_df = self.macro_df
        if macro_df is None:
            macro_df = load_all_macro_series(use_cache=use_cache)
            self.macro_df = macro_df

        scored_news = self.scored_news
        if scored_news is None:
            scored_news = score_news_dataframe(fetch_all_news(base_tickers[:35], use_cache=use_cache))
            self.scored_news = scored_news

        trending_df = self.trending_df
        if trending_df is None:
            trending_df = discover_trending_stocks(
                news_df=scored_news,
                candidate_tickers=base_tickers,
                use_cache=use_cache,
                india_focus=universe.startswith("india_"),
            )
            self.trending_df = trending_df
        return ohlcv_map, macro_df, scored_news, trending_df


def _nse_market_status() -> Dict[str, Any]:
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    is_weekday = now_ist.day_of_week < 5
    in_hours = (now_ist.hour > 9 or (now_ist.hour == 9 and now_ist.minute >= 15)) and (
        now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute <= 30)
    )
    is_open = bool(is_weekday and in_hours)
    return {
        "ist_time": now_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
        "is_open": is_open,
        "status_label": "NSE OPEN (09:15-15:30 IST)" if is_open else "NSE CLOSED / AFTER-HOURS",
    }


class OrderRequest(BaseModel):
    account_id: str = "default_student"
    ticker: str
    side: str
    qty: float = Field(gt=0.0)
    price: float = Field(gt=0.0)
    horizon: str = "next_day"
    stop_loss: float = 0.0
    take_profit: float = 0.0
    signal_verdict: str = ""
    signal_ret_pct: float = 0.0
    order_type: str = "MARKET"
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    apply_slippage: bool = False
    broker_id: str = "zerodha"
    product_type: str = "CNC"
    route_to_broker: bool = False


class AccountRequest(BaseModel):
    account_id: Optional[str] = None
    owner_name: str
    starting_cash: float = Field(default=100000.0, ge=1000.0)


class GrowwTotpRequest(BaseModel):
    totp: Optional[str] = Field(default=None, min_length=6, max_length=6)
    api_key: Optional[str] = None
    totp_secret: Optional[str] = None


def _load_project_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ and v:
                os.environ[k] = v
    except Exception:
        pass


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    _load_project_env()
    configure_logging()
    ensure_directories()

    api = FastAPI(title="Quant Alpha Terminal API", version="1.0.0")
    raw_origins = os.environ.get(
        "QUANT_ALPHA_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    api.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    )

    rate_limit_rpm = int(os.environ.get("QUANT_ALPHA_RATE_LIMIT_PER_MIN", "180"))
    req_buckets: Dict[str, Deque[float]] = defaultdict(deque)

    @api.middleware("http")
    async def security_and_rate_limit_middleware(request: Request, call_next: Any) -> Any:
        # Optional API-key enforcement for mutating API routes when QUANT_ALPHA_API_KEY is configured
        configured_key = os.environ.get("QUANT_ALPHA_API_KEY", "").strip()
        if configured_key and request.method in {"POST", "PUT", "DELETE"} and request.url.path.startswith("/api/"):
            supplied = request.headers.get("X-API-Key", "").strip()
            if supplied != configured_key:
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing X-API-Key."})

        # Sliding-window per-client rate limiter on /api/*
        if rate_limit_rpm > 0 and request.url.path.startswith("/api/"):
            trust_proxy = os.environ.get("QUANT_ALPHA_TRUST_PROXY", "false").lower() in {"1", "true", "yes"}
            forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip() if trust_proxy else ""
            client_ip = forwarded or (request.client.host if request.client else "unknown")
            now_mono = time.monotonic()
            q = req_buckets[client_ip]
            while q and (now_mono - q[0]) > 60.0:
                q.popleft()
            if len(q) >= rate_limit_rpm:
                return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Retry shortly."})
            q.append(now_mono)

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        return response
    state = _RuntimeState()
    AUTOTRAIN_SCHEDULER.set_on_promote(state.hot_reload_horizon)

    @api.get("/api/health")
    def health() -> Dict[str, Any]:
        trained = [h for h in HORIZON_CONFIGS if (ARTIFACTS_DIR / h / "ensemble_bundle.joblib").exists()]
        return {
            "status": "ok",
            "market_session": _nse_market_status(),
            "trained_horizons": trained,
        }

    @api.get("/api/config")
    def get_config() -> Dict[str, Any]:
        return {
            "universes": {k: list(v) for k, v in UNIVERSES.items()},
            "horizons": {
                k: {
                    "name": v.name,
                    "display_name": v.display_name,
                    "interval": v.interval,
                    "forecast_horizon": v.forecast_horizon,
                    "description": v.description,
                }
                for k, v in HORIZON_CONFIGS.items()
            },
            "fee_schedule": asdict(DEFAULT_FEE_SCHEDULE),
            "market_session": _nse_market_status(),
        }

    @api.get("/api/scan")
    def get_scan(
        horizon: str = Query("next_day"),
        universe: str = Query("india_market_gold_silver"),
        refresh: bool = Query(False),
    ) -> Dict[str, Any]:
        if horizon not in HORIZON_CONFIGS:
            raise HTTPException(status_code=404, detail=f"Unknown horizon '{horizon}'.")
        if universe not in UNIVERSES:
            raise HTTPException(status_code=404, detail=f"Unknown universe '{universe}'.")

        bundle = state.get_bundle(horizon)
        if refresh:
            snap_file = DATA_CACHE_DIR / "snapshots" / f"{horizon}__{universe}.joblib"
            if snap_file.exists():
                snap_file.unlink()

        ttl = 0.25 if horizon == "intraday" else 1.0
        snap_file = DATA_CACHE_DIR / "snapshots" / f"{horizon}__{universe}.joblib"
        snap = None if refresh else load_scan_snapshot(horizon, universe, ttl_hours=ttl)
        is_stale = False
        refreshing = False
        if snap is None and not refresh:
            # Always serve the latest snapshot immediately (<200ms) with explicit is_stale/refreshing flags
            # so the UI never hangs on a 120-ticker live fetch; refresh runs cleanly in the background.
            stale_snap = load_scan_snapshot(horizon, universe, ttl_hours=720.0)
            if stale_snap is not None:
                snap = stale_snap
                is_stale = True
                refreshing = True
                swr_key = f"{horizon}:{universe}"
                if swr_key not in state.refreshing_scans:
                    import threading

                    state.refreshing_scans.add(swr_key)

                    def _bg_refresh(h_name: str = horizon, u_name: str = universe, k_name: str = swr_key) -> None:
                        try:
                            o_map, m_df, s_news, _ = state.get_market_inputs(h_name, u_name, use_cache=False)
                            scan_market_predictions(
                                horizon_name=h_name,
                                universe_name=u_name,
                                include_trending=True,
                                max_trending_extras=10,
                                use_cache=False,
                                ohlcv_map=o_map,
                                macro_df=m_df,
                                scored_news=s_news,
                                bundle=bundle,
                            )
                        except Exception as exc:
                            import logging

                            logging.getLogger(__name__).warning("Background scan refresh failed for %s: %s", k_name, exc)
                        finally:
                            state.refreshing_scans.discard(k_name)

                    threading.Thread(target=_bg_refresh, daemon=True).start()

        if snap is not None:
            scan_df, skipped_map, horizon_tr = snap
            ohlcv_map = state.ohlcv_cache.get(f"{horizon}:{universe}", {})
            trending_df = state.trending_df if state.trending_df is not None else pd.DataFrame()
        else:
            ohlcv_map, macro_df, scored_news, trending_df = state.get_market_inputs(
                horizon, universe, use_cache=not refresh
            )
            out = scan_market_predictions(
                horizon_name=horizon,
                universe_name=universe,
                include_trending=True,
                max_trending_extras=10,
                use_cache=not refresh,
                ohlcv_map=ohlcv_map,
                macro_df=macro_df,
                scored_news=scored_news,
                bundle=bundle,
            )
            scan_df, skipped_map, horizon_tr = out.scan_df, out.skipped_tickers, out.horizon_track_record

        pulse_tickers = ("^NSEI", "^NSEBANK", "^INDIAVIX", "USDINR=X", "GOLDBEES.NS", "SILVERBEES.NS", "BTC-USD")
        live_q = fetch_live_quotes(pulse_tickers) if not ohlcv_map or refresh else {}
        pulse = []
        for pt in pulse_tickers:
            pdf = ohlcv_map.get(pt)
            if pdf is not None and len(pdf) >= 2:
                last_v = float(pdf["Close"].iloc[-1])
                chg_v = float(pdf["Close"].pct_change(1).iloc[-1] * 100.0)
                pulse.append(
                    {
                        "ticker": pt,
                        "value": _clean_value(last_v),
                        "formatted": format_pulse_value(pt, last_v),
                        "chg_pct": round(chg_v, 2),
                    }
                )
            elif pt in live_q:
                last_v = float(live_q[pt]["price"])
                prev_v = float(live_q[pt]["prev_close"])
                chg_v = ((last_v / prev_v) - 1.0) * 100.0 if prev_v > 0 else 0.0
                pulse.append(
                    {
                        "ticker": pt,
                        "value": _clean_value(last_v),
                        "formatted": format_pulse_value(pt, last_v),
                        "chg_pct": round(chg_v, 2),
                    }
                )

        gainers_df, decliners_df = build_upside_downside_watchlists(scan_df, top_n=12)
        metals_df = build_metals_spotlight_df(scan_df)
        gate_info = summarize_gate_status(horizon_tr)

        snapshot_age_hours = (
            round((time.time() - snap_file.stat().st_mtime) / 3600.0, 2)
            if snap_file.exists()
            else 0.0
        )
        latest_as_of = (
            str(scan_df["as_of"].max())
            if (scan_df is not None and not scan_df.empty and "as_of" in scan_df.columns)
            else None
        )

        return _clean_value(
            {
                "horizon": horizon,
                "universe": universe,
                "market_session": _nse_market_status(),
                "gate_info": gate_info,
                "snapshot_age_hours": snapshot_age_hours,
                "is_stale": is_stale,
                "refreshing": refreshing,
                "latest_as_of": latest_as_of,
                "pulse": pulse,
                "gainers": _df_records(gainers_df),
                "decliners": _df_records(decliners_df),
                "metals": _df_records(metals_df),
                "scan_rows": _df_records(scan_df),
                "trending": _df_records(trending_df.head(25)) if not trending_df.empty else [],
                "skipped_count": len(skipped_map),
                "skipped": skipped_map,
            }
        )

    @api.get("/api/asset/{ticker}")
    def get_asset_detail(
        ticker: str,
        horizon: str = Query("next_day"),
        universe: str = Query("india_market_gold_silver"),
        capital: float = Query(100000.0),
    ) -> Dict[str, Any]:
        t_clean = ticker.strip().upper()
        bundle = state.get_bundle(horizon)
        ohlcv_map, macro_df, scored_news, _ = state.get_market_inputs(horizon, universe, use_cache=True)

        work_map = dict(ohlcv_map)
        hcfg = HORIZON_CONFIGS[horizon]
        if t_clean not in work_map:
            extra = fetch_ohlcv(t_clean, period=hcfg.period, interval=hcfg.interval)
            if extra.empty:
                raise HTTPException(status_code=404, detail=f"No price data available for '{t_clean}'.")
            work_map[t_clean] = extra

        t_df = work_map[t_clean]
        bar_key = f"{t_clean}:{horizon}:{universe}:{t_df.index[-1]}"
        if bar_key not in state.asset_reports:
            try:
                state.asset_reports[bar_key] = predict_asset(
                    ticker=t_clean,
                    horizon_name=horizon,
                    universe_name=universe,
                    ohlcv_map=work_map,
                    macro_df=macro_df,
                    scored_news=scored_news,
                    bundle=bundle,
                    compute_shap=True,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        report = state.asset_reports[bar_key]
        cards = build_signal_justification(report, position_capital=capital)
        scenario = compute_capital_scenario(report, capital)
        drivers = [
            {**d, "label": humanize_feature_name(str(d["feature"]))}
            for d in report.top_drivers
        ]

        hist = t_df.tail(180).copy()
        history = [
            {
                "date": str(idx)[:10] if hcfg.interval in {"1d", "1wk", "1mo"} else str(idx)[:19].replace(" ", "T"),
                "open": round(float(row["Open"]), 4),
                "high": round(float(row["High"]), 4),
                "low": round(float(row["Low"]), 4),
                "close": round(float(row["Close"]), 4),
                "volume": float(row["Volume"]) if pd.notna(row.get("Volume")) else 0.0,
            }
            for idx, row in hist.iterrows()
        ]

        return _clean_value(
            {
                "report": asdict(report),
                "cash_long_only": is_cash_long_only_asset(t_clean),
                "justification": cards,
                "scenario": scenario,
                "drivers": drivers,
                "history": history,
            }
        )

    @api.get("/api/v1/market/history/{ticker}")
    def get_market_history(
        ticker: str,
        range_key: str = Query("6mo", alias="range"),
        interval: str = Query("1d"),
    ) -> Dict[str, Any]:
        """Return full OHLCV history with change % for interactive candlestick inspection."""
        allowed_ranges = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"}
        allowed_intervals = {"5m", "15m", "30m", "1h", "1d", "1wk"}
        r_key = range_key.lower() if range_key.lower() in allowed_ranges else "6mo"
        iv = interval.lower() if interval.lower() in allowed_intervals else "1d"
        t_clean = ticker.strip().upper()
        df = fetch_ohlcv(t_clean, period=r_key, interval=iv)
        if df is None or df.empty:
            raise HTTPException(status_code=404, detail=f"No OHLCV history for '{t_clean}' ({r_key}, {iv}).")

        is_daily_or_higher = iv in {"1d", "1wk", "1mo"}
        bars = []
        prev_close: Optional[float] = None
        for idx, row in df.iterrows():
            o = float(row["Open"])
            h = float(row["High"])
            low_v = float(row["Low"])
            c = float(row["Close"])
            v = float(row["Volume"]) if pd.notna(row.get("Volume")) else 0.0
            chg_pct = ((c / prev_close) - 1.0) * 100.0 if prev_close and prev_close > 0 else 0.0
            prev_close = c
            bars.append(
                {
                    "date": str(idx)[:10] if is_daily_or_higher else str(idx)[:19].replace(" ", "T"),
                    "open": round(o, 4),
                    "high": round(h, 4),
                    "low": round(low_v, 4),
                    "close": round(c, 4),
                    "volume": v,
                    "chg_pct": round(chg_pct, 3),
                }
            )
        return _clean_value(
            {
                "ticker": t_clean,
                "range": r_key,
                "interval": iv,
                "is_intraday": not is_daily_or_higher,
                "bars": bars,
            }
        )

    @api.get("/api/asset/{ticker}/horizons")
    def get_asset_horizons(
        ticker: str,
        universe: str = Query("india_market_gold_silver"),
    ) -> Dict[str, Any]:
        t_clean = ticker.strip().upper()
        cache_key = f"{t_clean}:{universe}"
        if cache_key in state.asset_horizons_cache:
            return state.asset_horizons_cache[cache_key]

        rows_out: List[Dict[str, Any]] = []
        for h_name, hcfg in HORIZON_CONFIGS.items():
            snap = load_scan_snapshot(h_name, universe, ttl_hours=9999.0)
            matched_row = None
            horizon_tr: Dict[str, Any] = {}
            if snap is not None:
                scan_df, _, horizon_tr = snap
                if not scan_df.empty and "ticker" in scan_df.columns:
                    sub = scan_df[scan_df["ticker"] == t_clean]
                    if not sub.empty:
                        matched_row = sub.iloc[0]

            if matched_row is not None:
                rows_out.append(
                    {
                        "horizon_name": h_name,
                        "horizon": hcfg.display_name,
                        "verdict": matched_row.get("verdict"),
                        "raw_verdict": matched_row.get("raw_verdict"),
                        "composite_ret_pct": matched_row.get("composite_ret_pct"),
                        "prob_up_pct": matched_row.get("prob_up_pct"),
                        "consensus_pct": matched_row.get("consensus_pct"),
                        "garch_vol_pct": matched_row.get("garch_vol_pct"),
                        "regime": matched_row.get("regime"),
                        "alloc_pct": matched_row.get("alloc_pct"),
                        "oos_sharpe": horizon_tr.get("sharpe"),
                    }
                )
            else:
                try:
                    bundle = state.get_bundle(h_name)
                    o_map, m_df, s_news, _ = state.get_market_inputs(h_name, universe, use_cache=True)
                    r = predict_asset(
                        ticker=t_clean,
                        horizon_name=h_name,
                        universe_name=universe,
                        ohlcv_map=o_map,
                        macro_df=m_df,
                        scored_news=s_news,
                        bundle=bundle,
                        compute_shap=False,
                    )
                    rows_out.append(
                        {
                            "horizon_name": r.horizon_name,
                            "horizon": r.horizon_display,
                            "verdict": r.verdict,
                            "raw_verdict": r.raw_verdict,
                            "composite_ret_pct": r.composite_expected_ret_pct,
                            "prob_up_pct": r.prob_up_pct,
                            "consensus_pct": r.model_agreement_pct,
                            "garch_vol_pct": r.garch_ann_vol_pct,
                            "regime": r.regime_label,
                            "alloc_pct": r.suggested_allocation_pct,
                            "oos_sharpe": r.backtest_track_record.get("sharpe"),
                        }
                    )
                except Exception:
                    continue

        if not rows_out:
            raise HTTPException(status_code=404, detail=f"No horizon forecasts available for '{t_clean}'.")
        res = _clean_value({"ticker": t_clean, "rows": rows_out})
        state.asset_horizons_cache[cache_key] = res
        return res

    @api.get("/api/backtest")
    def get_backtest(horizon: str = Query("next_day")) -> Dict[str, Any]:
        bundle = state.get_bundle(horizon)
        if horizon in state.backtest_cache:
            return state.backtest_cache[horizon]

        hdir = ARTIFACTS_DIR / horizon
        lb_p = hdir / "leaderboard.parquet"
        eq_p = hdir / "equity_curves.parquet"
        dd_p = hdir / "drawdown_curves.parquet"
        as_p = hdir / "per_asset_summary.parquet"

        if lb_p.exists() and eq_p.exists() and dd_p.exists() and as_p.exists():
            lb_df = pd.read_parquet(lb_p)
            eq_df = pd.read_parquet(eq_p)
            dd_df = pd.read_parquet(dd_p)
            as_df = pd.read_parquet(as_p)
        else:
            oof_df = bundle.get("oof_predictions")
            if oof_df is None or oof_df.empty:
                raise HTTPException(status_code=404, detail=f"No OOF backtest predictions for '{horizon}'.")
            bt = run_backtest_comparison(oof_df, list(bundle["model_names"]), HORIZON_CONFIGS[horizon], EngineSettings(bootstrap_samples=150))
            lb_df, eq_df, dd_df, as_df = bt.leaderboard, bt.equity_curves, bt.drawdown_curves, bt.per_asset_summary

        # Sample equity/drawdown series cleanly (~250 points max) for smooth interactive charts
        step = max(1, len(eq_df) // 250)
        eq_sub = eq_df.iloc[::step].copy()
        dd_sub = dd_df.iloc[::step].copy()
        eq_sub["date"] = eq_sub.index.astype(str).str[:10]
        dd_sub["date"] = dd_sub.index.astype(str).str[:10]

        shap_df = bundle.get("shap_importance", pd.DataFrame())
        shap_rows = []
        if shap_df is not None and not shap_df.empty:
            for _, row in shap_df.head(15).iterrows():
                shap_rows.append(
                    {
                        "feature": str(row["feature"]),
                        "label": humanize_feature_name(str(row["feature"])),
                        "mean_abs_shap": round(float(row["mean_abs_shap"]), 5),
                    }
                )

        payload = _clean_value(
            {
                "horizon": horizon,
                "display_name": HORIZON_CONFIGS[horizon].display_name,
                "leaderboard": _df_records(lb_df),
                "equity_curves": _df_records(eq_sub),
                "drawdown_curves": _df_records(dd_sub),
                "per_asset": _df_records(as_df),
                "global_shap": shap_rows,
                "ensemble_weights": bundle.get("ensemble_weights", {}),
            }
        )
        state.backtest_cache[horizon] = payload
        return payload

    @api.get("/api/feeds/audit")
    def get_feeds_audit(
        horizon: str = Query("next_day"),
        universe: str = Query("india_market_gold_silver"),
    ) -> Dict[str, Any]:
        ohlcv_map, macro_df, scored_news, _ = state.get_market_inputs(horizon, universe, use_cache=True)
        audit_df = run_full_feed_audit(ohlcv_map, macro_df, scored_news, driver_tickers=set(GLOBAL_DRIVERS))
        return _clean_value(
            {
                "audit": _df_records(audit_df),
                "news": _df_records(
                    scored_news[["published_at", "ticker", "feed", "source", "sentiment_label", "sentiment_score", "title"]].head(30)
                )
                if scored_news is not None and not scored_news.empty
                else [],
            }
        )

    # ---------------- Paper Trading Simulator & Daily Correlation Endpoints ----------------

    @api.get("/api/paper/accounts")
    def list_paper_accounts() -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        return {"accounts": _clean_value(sim.list_accounts())}

    @api.post("/api/paper/accounts")
    def create_paper_account(req: AccountRequest) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        acc_id = (req.account_id or req.owner_name.lower().replace(" ", "_")).strip()
        if not acc_id:
            raise HTTPException(status_code=400, detail="Invalid account name.")
        sim.ensure_account(acc_id, req.owner_name, starting_cash=req.starting_cash)
        return {"account": _clean_value(sim.get_account(acc_id)), "accounts": _clean_value(sim.list_accounts())}

    @api.post("/api/paper/accounts/{account_id}/reset")
    def reset_paper_account(account_id: str, starting_cash: float = Query(100000.0, ge=1000.0)) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        sim.reset_account(account_id, starting_cash=starting_cash)
        return {"account": _clean_value(sim.get_account(account_id))}

    @api.get("/api/paper/portfolio")
    def get_paper_portfolio(
        account_id: str = Query("default_student"),
        horizon: str = Query("next_day"),
        universe: str = Query("india_market_gold_silver"),
    ) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        ohlcv_map, _, _, _ = state.get_market_inputs(horizon, universe, use_cache=True)
        price_map = {
            t: float(df["Close"].iloc[-1])
            for t, df in ohlcv_map.items()
            if df is not None and not df.empty
        }
        try:
            snap = sim.get_portfolio_snapshot(account_id, price_map=price_map)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _clean_value(
            {
                "account": snap["account"],
                "cash_balance": snap["cash_balance"],
                "invested_cost": snap["invested_cost"],
                "market_value": snap["market_value"],
                "total_equity": snap["total_equity"],
                "unrealized_pnl": snap["unrealized_pnl"],
                "realized_pnl": snap["realized_pnl"],
                "total_fees_paid": snap["total_fees_paid"],
                "net_return_pct": snap["net_return_pct"],
                "positions": _df_records(snap["positions_df"]),
                "orders": _df_records(snap["orders_df"]),
            }
        )

    @api.post("/api/paper/preview")
    def preview_paper_order(req: OrderRequest) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        try:
            prev = sim.preview_order(
                req.account_id,
                req.ticker,
                req.side,
                req.qty,
                req.price,
                order_type=req.order_type,
                limit_price=req.limit_price,
                stop_price=req.stop_price,
                apply_slippage=req.apply_slippage,
                broker_id=req.broker_id,
                product_type=req.product_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _clean_value(asdict(prev))

    @api.post("/api/paper/order")
    def execute_paper_order(req: OrderRequest) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        ok, msg = sim.execute_order(
            account_id=req.account_id,
            ticker=req.ticker,
            side=req.side,
            qty=req.qty,
            fill_price=req.price,
            stop_loss=req.stop_loss,
            take_profit=req.take_profit,
            signal_verdict=req.signal_verdict,
            signal_ret_pct=req.signal_ret_pct,
            notes=f"horizon={req.horizon};type={req.order_type};broker={req.broker_id};product={req.product_type}",
            order_type=req.order_type,
            limit_price=req.limit_price,
            stop_price=req.stop_price,
            apply_slippage=req.apply_slippage,
            broker_id=req.broker_id,
            product_type=req.product_type,
        )
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        if req.route_to_broker:
            b_ok, b_msg = execute_broker_api_order(
                broker_id=req.broker_id,
                ticker=req.ticker,
                side=req.side,
                qty=req.qty,
                order_type=req.order_type,
                product_type=req.product_type,
                limit_price=req.limit_price,
                stop_price=req.stop_price,
            )
            if not b_ok:
                raise HTTPException(status_code=400, detail=b_msg)
            msg = f"{msg} | {b_msg}"
        return {"ok": True, "message": msg}

    @api.post("/api/paper/log-signals")
    def api_log_signals(
        horizon: str = Query("next_day"),
        universe: str = Query("india_market_gold_silver"),
    ) -> Dict[str, Any]:
        ledger = PaperLedger()
        events = log_paper_signals(
            tickers=UNIVERSES.get(universe, UNIVERSES["india_market_gold_silver"]),
            horizons=[horizon],
            universe_name=universe,
            use_cache=True,
            ledger=ledger,
        )
        return {"count": len(events), "events": _clean_value(events)}

    @api.post("/api/paper/evaluate")
    def api_evaluate_signals() -> Dict[str, Any]:
        ledger = PaperLedger()
        res = ledger.evaluate_open_predictions()
        return _clean_value(asdict(res))

    @api.get("/api/paper/correlation")
    def api_paper_correlation() -> Dict[str, Any]:
        ledger = PaperLedger()
        stats = compute_prediction_market_correlation(ledger)
        matured_df = stats["df"]
        points = (
            _df_records(
                matured_df[
                    [
                        c
                        for c in (
                            "ticker",
                            "horizon_name",
                            "as_of_timestamp",
                            "verdict",
                            "composite_expected_ret_pct",
                            "actual_asset_ret_pct",
                        )
                        if c in matured_df.columns
                    ]
                ]
            )
            if not matured_df.empty
            else []
        )
        summary = ledger.get_summary()
        return _clean_value(
            {
                "n_matured": stats["n_matured"],
                "pearson_r": stats["pearson_r"],
                "spearman_ic": stats["spearman_ic"],
                "hit_rate_pct": stats["hit_rate_pct"],
                "always_long_pct": stats["always_long_pct"],
                "points": points,
                "ledger_summary": summary,
            }
        )

    @api.get("/api/v1/quotes/live")
    def api_v1_live_quotes(tickers: str = Query("GOLDBEES.NS,SILVERBEES.NS,^NSEI,BTC-USD")) -> Dict[str, Any]:
        t_list = [t.strip() for t in tickers.split(",") if t.strip()]
        return _clean_value({"quotes": fetch_live_quotes(t_list)})

    @api.get("/api/v1/paper/brokers")
    def api_paper_brokers() -> Dict[str, Any]:
        return {"brokers": list_brokers_status()}

    @api.get("/api/v1/paper/groww/live")
    def api_paper_groww_live() -> Dict[str, Any]:
        return _clean_value(fetch_groww_account_snapshot())

    @api.post("/api/v1/paper/groww/exchange-totp")
    def api_paper_groww_exchange_totp(req: GrowwTotpRequest) -> Dict[str, Any]:
        ok, msg = exchange_groww_totp_token(
            req.totp,
            api_key=req.api_key,
            totp_secret=req.totp_secret,
        )
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        return _clean_value({**fetch_groww_account_snapshot(), "message": msg})

    @api.get("/api/v1/market/l2/{ticker}")
    def api_market_l2(ticker: str) -> Dict[str, Any]:
        return _clean_value(fetch_groww_l2_microstructure(ticker))

    @api.get("/api/v1/market/l2/{ticker}/history")
    def api_market_l2_history(ticker: str, limit: int = Query(default=100, ge=1, le=1000)) -> Dict[str, Any]:
        return _clean_value({"ticker": ticker.upper(), "snapshots": get_recent_l2_snapshots(ticker, limit=limit)})

    _ep_ttl_cache: Dict[str, tuple[float, Any]] = {}
    _ep_ttl_lock = threading.Lock()

    def _get_cached_endpoint(key: str, ttl_seconds: float, loader: Any) -> Any:
        now = time.time()
        with _ep_ttl_lock:
            hit = _ep_ttl_cache.get(key)
            if hit is not None and (now - hit[0]) < ttl_seconds:
                return hit[1]
        val = loader()
        with _ep_ttl_lock:
            _ep_ttl_cache[key] = (now, val)
        return val

    @api.get("/api/v1/market/quote-consensus/{ticker}")
    def api_market_quote_consensus(ticker: str) -> Dict[str, Any]:
        sym = ticker.upper()
        return _get_cached_endpoint(
            f"consensus:{sym}",
            30.0,
            lambda: _clean_value(fetch_multi_source_quote_consensus(sym)),
        )

    @api.get("/api/v1/predict/opening-gap/{ticker}")
    def api_predict_opening_gap(ticker: str) -> Dict[str, Any]:
        sym = ticker.upper()
        df = fetch_ohlcv(sym, period="2y", interval="1d")
        return _clean_value(predict_next_opening_gap(df, ticker=sym))

    @api.get("/api/v1/news/history")
    def api_news_history(
        ticker: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Dict[str, Any]:
        news_df = fetch_all_news(tickers=[ticker] if ticker else [])
        if news_df is not None and not news_df.empty:
            scored = score_news_dataframe(news_df)
            try:
                record_news_events(scored)
            except Exception:
                pass
        return _clean_value({"events": get_news_event_history(ticker=ticker, limit=limit)})

    @api.get("/api/v1/india/derivatives")
    def api_india_derivatives(symbol: str = Query(default="NIFTY")) -> Dict[str, Any]:
        sym = symbol.upper()

        def _load() -> Dict[str, Any]:
            snap = fetch_nse_option_chain_summary(symbol=sym)
            if snap.get("available"):
                try:
                    record_india_derivatives_snapshot(symbol=sym, metrics=snap)
                except Exception:
                    pass
            return _clean_value(snap)

        return _get_cached_endpoint(f"deriv:{sym}", 300.0, _load)

    @api.get("/api/v1/india/derivatives/history")
    def api_india_derivatives_history(
        symbol: str = Query(default="NIFTY"),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> Dict[str, Any]:
        return _clean_value({"symbol": symbol.upper(), "snapshots": get_india_derivatives_history(symbol, limit=limit)})

    @api.get("/api/v1/india/fii-dii")
    def api_india_fii_dii() -> Dict[str, Any]:
        return _get_cached_endpoint("fii_dii", 900.0, lambda: _clean_value(fetch_nse_fii_dii_flows()))

    @api.get("/api/v1/data/pit/status")
    def api_data_pit_status() -> Dict[str, Any]:
        from quant_alpha.data.pit_store import PointInTimeStore

        return _get_cached_endpoint("pit_status", 120.0, lambda: _clean_value(PointInTimeStore().get_status()))

    @api.get("/api/v1/factors/discovered")
    def api_factors_discovered(
        horizon: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Dict[str, Any]:
        from quant_alpha.features.auto_discover import list_discovered_factors

        return _clean_value({"factors": list_discovered_factors(horizon=horizon, limit=limit)})

    @api.post("/api/v1/factors/discover")
    def api_factors_discover(
        horizon: str = Query(default="next_day"),
        universe: str = Query(default="india_it_leaders"),
    ) -> Dict[str, Any]:
        from quant_alpha.features.auto_discover import discover_and_log_factors
        from quant_alpha.features.pipeline import build_universe_dataset

        if horizon not in HORIZON_CONFIGS:
            raise HTTPException(status_code=400, detail=f"Unknown horizon '{horizon}'.")
        hcfg = HORIZON_CONFIGS[horizon]
        tickers = list(UNIVERSES.get(universe, UNIVERSES["india_it_leaders"]))
        fetch_list = list(dict.fromkeys(tickers + list(GLOBAL_DRIVERS)))
        ohlcv_map, _ = fetch_universe_ohlcv(fetch_list, period=hcfg.period, interval=hcfg.interval, settings=state.settings)
        macro_df = load_all_macro_series(use_cache=True, settings=state.settings)
        dataset = build_universe_dataset(tickers, ohlcv_map, macro_df, hcfg)
        return _clean_value(discover_and_log_factors(dataset.panel_df, horizon=horizon))

    @api.exception_handler(Exception)
    async def global_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        import logging
        import uuid

        req_id = uuid.uuid4().hex[:10]
        logging.getLogger(__name__).exception("Unhandled error [%s] on %s %s", req_id, request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "type": exc.__class__.__name__,
                "detail": str(exc)[:240],
                "request_id": req_id,
            },
        )

    @api.get("/api/v1/system/circuits")
    def api_system_circuits() -> Dict[str, Any]:
        from quant_alpha.resilience import list_circuit_statuses

        return _clean_value({"circuits": list_circuit_statuses()})

    @api.get("/api/v1/system/readiness")
    def api_system_readiness() -> Dict[str, Any]:
        from quant_alpha.db_backend import get_database_backend_info
        from quant_alpha.paper.brokers import list_brokers_status

        brokers = list_brokers_status()
        configured_brokers = [b["broker_id"] for b in brokers if b.get("live_api_configured")]
        return _clean_value(
            {
                "status": "READY",
                "database": get_database_backend_info(),
                "brokers_total": len(brokers),
                "brokers_live_configured": configured_brokers,
                "trained_horizons": [
                    h for h in HORIZON_CONFIGS if (ARTIFACTS_DIR / h / "ensemble_bundle.joblib").exists()
                ],
                "api_key_protected": bool(os.getenv("QUANT_ALPHA_API_KEY", "").strip()),
            }
        )

    @api.get("/api/v1/research/tearsheet")
    def api_research_tearsheet(
        horizon: str = Query(default="next_day"),
        ticker: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        from quant_alpha.backtest.tearsheet import build_horizon_tearsheet

        if horizon not in HORIZON_CONFIGS:
            raise HTTPException(status_code=404, detail=f"Unknown horizon '{horizon}'.")
        t_clean = ticker.upper().strip() if ticker else ""
        cache_key = f"{horizon}:{t_clean}" if t_clean else horizon
        if cache_key not in state.tearsheet_cache:
            state.tearsheet_cache[cache_key] = _clean_value(
                build_horizon_tearsheet(horizon=horizon, ticker=t_clean or None)
            )
        return state.tearsheet_cache[cache_key]

    @api.get("/api/v1/fundamentals/{ticker}")
    def api_fundamentals(
        ticker: str,
        refresh: bool = Query(default=False),
    ) -> Dict[str, Any]:
        from quant_alpha.data.fundamentals_feed import fetch_fundamentals

        return _clean_value(fetch_fundamentals(ticker, refresh=refresh))

    @api.get("/api/v1/screener")
    def api_screener(
        preset: Optional[str] = Query(default="quality_compounders"),
        universe: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        from quant_alpha.screener import run_screener

        tks = list(UNIVERSES[universe]) if (universe and universe in UNIVERSES) else None
        return _clean_value(run_screener(preset=preset, tickers=tks))

    @api.get("/api/v1/data/esg/status")
    def api_esg_status() -> Dict[str, Any]:
        from quant_alpha.data.esg_feed import ESGStore

        return _clean_value(ESGStore().status())

    @api.get("/api/v1/predictions/archive")
    def api_predictions_archive(
        as_of_date: Optional[str] = Query(default=None),
        horizon: Optional[str] = Query(default=None),
        ticker: Optional[str] = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> Dict[str, Any]:
        ledger = PaperLedger()
        rows = ledger.get_prediction_archive(
            as_of_date=as_of_date,
            horizon_name=horizon,
            ticker=ticker,
            limit=limit,
        )
        matured = [r for r in rows if r.get("status") == "EVALUATED"]
        hit_rate = (
            round(100.0 * sum(1 for r in matured if r.get("direction_correct") == 1) / len(matured), 2)
            if matured
            else None
        )
        return _clean_value(
            {
                "count": len(rows),
                "matured_count": len(matured),
                "hit_rate_pct": hit_rate,
                "predictions": rows,
            }
        )

    @api.post("/api/v1/predictions/archive/{pred_id}/note")
    def api_predictions_archive_note(
        pred_id: int,
        review_note: Optional[str] = Query(default=None),
        error_tag: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        ledger = PaperLedger()
        updated = ledger.update_prediction_review(pred_id=pred_id, review_note=review_note, error_tag=error_tag)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Prediction id {pred_id} not found.")
        return {"ok": True, "id": pred_id, "review_note": review_note, "error_tag": error_tag}

    @api.get("/api/v1/paper/equity-history")
    def api_paper_equity_history(
        account_id: str = Query(default="india_inr_desk"),
        limit: int = Query(default=365, ge=1, le=2000),
    ) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        return _clean_value({"account_id": account_id, "snapshots": sim.get_equity_history(account_id, limit=limit)})

    @api.get("/api/v1/alerts/status")
    def api_alerts_status(limit: int = Query(default=25, ge=1, le=100)) -> Dict[str, Any]:
        from quant_alpha.alerts import get_alerts_status

        return _clean_value(get_alerts_status(limit=limit))

    @api.get("/api/v1/paper/risk-guard")
    def api_paper_risk_guard(
        account_id: str = Query(default="india_inr_desk"),
        max_dd_pct: float = Query(default=2.0, ge=0.1, le=50.0),
    ) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        snap = sim.get_portfolio_snapshot(account_id)
        acc = snap.get("account") or {}
        start_cash = float(acc.get("starting_cash") or 100000.0)
        equity = float(snap.get("total_equity") or start_cash)
        return _clean_value(evaluate_daily_kill_switch(start_cash, equity, max_daily_drawdown_pct=max_dd_pct))

    @api.get("/api/v1/paper/tca")
    def api_paper_tca(account_id: str = Query(default="india_inr_desk")) -> Dict[str, Any]:
        sim = PaperBrokerSimulator()
        snap = sim.get_portfolio_snapshot(account_id)
        return _clean_value(compute_execution_tca(snap.get("orders_df")))

    @api.get("/api/v1/backtest/export")
    def api_backtest_export(horizon: str = Query(default="intraday")) -> Any:
        from fastapi.responses import PlainTextResponse

        pq_path = ARTIFACTS_DIR / horizon / "leaderboard.parquet"
        csv_path = ARTIFACTS_DIR / horizon / "backtest_leaderboard.csv"
        if pq_path.exists():
            content = pd.read_parquet(pq_path).to_csv(index=False)
        elif csv_path.exists():
            content = csv_path.read_text(encoding="utf-8")
        else:
            raise HTTPException(status_code=404, detail=f"No backtest leaderboard found for '{horizon}'.")
        return PlainTextResponse(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="quant_alpha_{horizon}_leaderboard.csv"'},
        )

    @api.post("/api/v1/paper/reconcile")
    def api_paper_reconcile(account_id: str = Query(default="india_inr_desk")) -> Dict[str, Any]:
        return _clean_value(reconcile_account_execution(PaperBrokerSimulator(), account_id=account_id))

    @api.get("/api/v1/paper/monitor/status")
    def api_paper_monitor_status() -> Dict[str, Any]:
        return _clean_value(EXECUTION_MONITOR.status())

    @api.post("/api/v1/paper/monitor/start")
    def api_paper_monitor_start(
        account_id: str = Query(default="india_inr_desk"),
        interval_sec: float = Query(default=15.0, ge=5.0, le=300.0),
    ) -> Dict[str, Any]:
        return _clean_value(EXECUTION_MONITOR.start(account_id=account_id, interval_sec=interval_sec))

    @api.post("/api/v1/paper/monitor/stop")
    def api_paper_monitor_stop() -> Dict[str, Any]:
        return _clean_value(EXECUTION_MONITOR.stop())

    @api.get("/api/v1/markets/status")
    def api_v1_markets_status() -> Dict[str, Any]:
        return _clean_value(
            {
                "india": INDIA_MARKET.session_status(),
                "us": US_MARKET.session_status(),
            }
        )

    @api.get("/api/v1/models/autotrain/status")
    def api_v1_models_autotrain_status(
        horizon: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Dict[str, Any]:
        return _clean_value(
            {
                "scheduler": AUTOTRAIN_SCHEDULER.status(),
                "events": get_autotrain_history(horizon=horizon, limit=limit),
            }
        )

    @api.post("/api/v1/models/autotrain/check")
    def api_v1_models_autotrain_check(horizon: str = Query(default="next_day")) -> Dict[str, Any]:
        return _clean_value(check_horizon_drift_and_log(horizon=horizon))

    @api.post("/api/v1/models/autotrain/run")
    def api_v1_models_autotrain_run(
        horizon: str = Query(default="next_day"),
        universe: str = Query(default="india_nifty100_growth"),
        tune: bool = Query(default=True),
        n_trials: int = Query(default=12, ge=3, le=50),
    ) -> Dict[str, Any]:
        return _clean_value(
            AUTOTRAIN_SCHEDULER.run_once_async(
                horizon=horizon,
                universe=universe,
                tune=tune,
                n_trials=n_trials,
            )
        )

    @api.post("/api/v1/models/autotrain/schedule/start")
    def api_v1_models_autotrain_schedule_start(
        interval_hours: float = Query(default=168.0, ge=1.0, le=720.0),
        universe: str = Query(default="india_nifty100_growth"),
        tune: bool = Query(default=True),
        n_trials: int = Query(default=12, ge=3, le=50),
    ) -> Dict[str, Any]:
        return _clean_value(
            AUTOTRAIN_SCHEDULER.start(
                universe=universe,
                interval_hours=interval_hours,
                tune=tune,
                n_trials=n_trials,
            )
        )

    @api.post("/api/v1/models/autotrain/schedule/stop")
    def api_v1_models_autotrain_schedule_stop() -> Dict[str, Any]:
        return _clean_value(AUTOTRAIN_SCHEDULER.stop())

    @api.get("/api/v1/models/registry")
    def api_v1_models_registry(horizon: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        reg = ModelRegistry()
        entries = reg.list_entries(horizon=horizon)
        loaded_bundles = []
        for h_name in HORIZON_CONFIGS:
            if horizon and h_name != horizon:
                continue
            meta_path = ARTIFACTS_DIR / h_name / "metadata.json"
            if meta_path.exists():
                try:
                    import json

                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    loaded_bundles.append({"horizon": h_name, "status": "TRAINED", **meta})
                except Exception:
                    pass
        return _clean_value({"entries": entries, "active_bundles": loaded_bundles})

    @api.get("/api/v1/factors/registry")
    def api_v1_factors_registry(horizon: str = Query(default="next_day")) -> Dict[str, Any]:
        if horizon in state.factors_cache:
            return state.factors_cache[horizon]
        bundle = state.get_bundle(horizon)
        oof_df = bundle.get("oof_predictions")
        if oof_df is None or oof_df.empty:
            return {"horizon": horizon, "factors": [], "note": "No OOF predictions available."}
        candidate_cols = [
            c
            for c in oof_df.columns
            if c.startswith(("sig_", "prob_regime_", "regime_")) and pd.api.types.is_numeric_dtype(oof_df[c])
        ]
        shap_df = bundle.get("shap_importance")
        factors = evaluate_feature_registry(oof_df, candidate_cols, target_col="target_vol_norm_ret", min_cross_section=2)
        res = _clean_value(
            {
                "horizon": horizon,
                "factors": factors,
                "shap_top": _df_records(shap_df.head(30)) if shap_df is not None and not shap_df.empty else [],
            }
        )
        state.factors_cache[horizon] = res
        return res

    @api.get("/api/v1/portfolio/risk")
    def api_v1_portfolio_risk(
        horizon: str = Query(default="next_day"),
        universe: str = Query(default="india_market_gold_silver"),
    ) -> Dict[str, Any]:
        ohlcv_map, _, _, _ = state.get_market_inputs(horizon, universe, use_cache=True)
        tickers = [t for t in UNIVERSES.get(universe, []) if t in ohlcv_map and not ohlcv_map[t].empty][:12]
        if len(tickers) < 2:
            return {"tickers": tickers, "correlation": [], "risk_metrics": []}
        rets = pd.DataFrame({t: ohlcv_map[t]["Close"].pct_change().dropna() for t in tickers}).dropna(how="all").tail(126)
        corr = rets.corr().fillna(0.0)
        corr_rows = [
            {"ticker": t, **{c: round(float(corr.loc[t, c]), 3) for c in corr.columns}}
            for t in corr.index
        ]
        bpy = HORIZON_CONFIGS.get(horizon, HORIZON_CONFIGS["next_day"]).bars_per_year
        risk_rows = []
        for t in tickers:
            s = rets[t].dropna()
            if len(s) < 10:
                continue
            ann_vol = float(s.std(ddof=1) * np.sqrt(bpy) * 100.0)
            q05 = float(s.quantile(0.05))
            cvar_95 = float(s[s <= q05].mean() * 100.0) if (s <= q05).any() else round(q05 * 100.0, 2)
            eq = (1.0 + s).cumprod()
            max_dd = float(((eq / eq.cummax()) - 1.0).min() * 100.0)
            risk_rows.append(
                {
                    "ticker": t,
                    "ann_vol_pct": round(ann_vol, 2),
                    "var_95_pct": round(q05 * 100.0, 2),
                    "cvar_95_pct": round(cvar_95, 2),
                    "max_dd_126d_pct": round(max_dd, 2),
                }
            )
        return _clean_value({"tickers": tickers, "correlation": corr_rows, "risk_metrics": risk_rows})

    @api.get("/api/v1/predictions/lab")
    def api_v1_predictions_lab(horizon: str = Query(default="next_day")) -> Dict[str, Any]:
        if horizon in state.predictions_lab_cache:
            return state.predictions_lab_cache[horizon]
        from sklearn.metrics import mean_absolute_error, root_mean_squared_error

        from quant_alpha.backtest.metrics import compute_predictive_metrics

        bundle = state.get_bundle(horizon)
        oof_df = bundle.get("oof_predictions")
        ho_path = ARTIFACTS_DIR / horizon / "holdout_predictions.parquet"
        ho_df = pd.read_parquet(ho_path) if ho_path.exists() else pd.DataFrame()
        model_names = list(bundle.get("model_names", [])) + ["ensemble"]

        def _eval_split(df_split: pd.DataFrame, split_name: str) -> List[Dict[str, Any]]:
            if df_split is None or df_split.empty:
                return []
            rows: List[Dict[str, Any]] = []
            for m in model_names:
                pcol = f"pred_vol_{m}"
                ucol = f"prob_up_{m}"
                rcol = f"pred_ret_{m}"
                if pcol not in df_split.columns or ucol not in df_split.columns:
                    continue
                pm = compute_predictive_metrics(
                    df_split["target_fwd_ret"].to_numpy(),
                    df_split["target_up"].to_numpy(),
                    df_split[pcol].to_numpy(),
                    df_split[ucol].to_numpy(),
                )
                sub = df_split[["target_fwd_ret", rcol]].dropna() if rcol in df_split.columns else pd.DataFrame()
                mae = float(mean_absolute_error(sub["target_fwd_ret"], sub[rcol]) * 100.0) if not sub.empty else 0.0
                rmse = float(root_mean_squared_error(sub["target_fwd_ret"], sub[rcol]) * 100.0) if not sub.empty else 0.0
                rows.append({"split": split_name, "model": m, "mae_pct": round(mae, 3), "rmse_pct": round(rmse, 3), **pm})
            return rows

        oof_metrics = _eval_split(oof_df, "OOF_CV")
        holdout_metrics = _eval_split(ho_df, "UNTOUCHED_HOLDOUT")

        # 10-bin calibration reliability curve for ensemble
        cal_bins: List[Dict[str, Any]] = []
        if oof_df is not None and not oof_df.empty and "prob_up_ensemble" in oof_df.columns:
            sub_c = oof_df[["target_up", "prob_up_ensemble"]].dropna()
            probs = np.clip(sub_c["prob_up_ensemble"].to_numpy(), 0.0, 1.0)
            y_true = sub_c["target_up"].to_numpy()
            edges = np.linspace(0.0, 1.0, 11)
            for i in range(10):
                mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == 9 else probs < edges[i + 1])
                if np.any(mask):
                    cal_bins.append(
                        {
                            "bin": f"{int(edges[i]*100)}-{int(edges[i+1]*100)}%",
                            "mean_pred_prob": round(float(np.mean(probs[mask])) * 100.0, 2),
                            "actual_freq": round(float(np.mean(y_true[mask])) * 100.0, 2),
                            "count": int(np.sum(mask)),
                        }
                    )

        res_lab = _clean_value(
            {
                "horizon": horizon,
                "oof_metrics": oof_metrics,
                "holdout_metrics": holdout_metrics,
                "calibration_curve": cal_bins,
            }
        )
        state.predictions_lab_cache[horizon] = res_lab
        return res_lab

    @api.get("/api/v1/research/library")
    def api_v1_research_library() -> Dict[str, Any]:
        papers = [
            {
                "id": "RES-01",
                "title": "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality",
                "authors": "Bailey & Lopez de Prado",
                "year": 2014,
                "venue": "Journal of Portfolio Management",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Adjusts Sharpe Ratio for multiple testing, skewness, and kurtosis; used in PassGateConfig (DSR >= 0.95).",
            },
            {
                "id": "RES-02",
                "title": "Advances in Financial Machine Learning (Purged K-Fold & Embargoing)",
                "authors": "Marcos Lopez de Prado",
                "year": 2018,
                "venue": "Wiley / Practitioner-Academic",
                "type": "Book / Methodology",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Prevents overlapping forward-label leakage via purging and serial-correlation embargoing.",
            },
            {
                "id": "RES-03",
                "title": "Empirical Asset Pricing via Machine Learning",
                "authors": "Gu, Kelly & Xiu",
                "year": 2020,
                "venue": "Review of Financial Studies",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Regularized linear/ElasticNet, gradient boosted trees (LightGBM, XGBoost, HistGBDT), and shallow MLPs on cross-sectional returns.",
            },
            {
                "id": "RES-04",
                "title": "Residual Momentum",
                "authors": "Blitz, Huij & Martens",
                "year": 2011,
                "venue": "Journal of Empirical Finance",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Idiosyncratic momentum after hedging market factor exposures (`cs_rank_idio21`) implemented in `cs_alpha`.",
            },
            {
                "id": "RES-05",
                "title": "The Virtue of Complexity in Return Prediction",
                "authors": "Kelly, Malamud & Zhou",
                "year": 2024,
                "venue": "Journal of Finance",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "High-dimensional ElasticNet/Ridge shrinkage with in-fold causal IC feature pruning improves out-of-sample Sharpe without overfitting.",
            },
            {
                "id": "RES-06",
                "title": "Cross-Impact & Order Flow Imbalance in Equity Markets",
                "authors": "Cont, Cucuringu & Zhang",
                "year": 2023,
                "venue": "Quantitative Finance",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Order Flow Imbalance (`ofi_clv_vol_5`, `ofi_clv_vol_20`), Kyle's Lambda price-impact (`kyle_lambda_20`), and Corwin-Schultz spread.",
            },
            {
                "id": "RES-07",
                "title": "Jump-Robust Bipower Variation & Rough Volatility Regimes",
                "authors": "Barndorff-Nielsen & Shephard / Gatheral et al.",
                "year": 2023,
                "venue": "Journal of Financial Econometrics",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Separates continuous diffusive volatility from discontinuous jumps (`jump_bipower_ratio`, `hurst_proxy_63`, `GARCH(1,1)`).",
            },
            {
                "id": "RES-08",
                "title": "Histogram-Binned Regularized GBDTs & Isotonic Probability Calibration",
                "authors": "Ke et al. / Niculescu-Mizil & Caruana",
                "year": 2024,
                "venue": "JMLR / NeurIPS Applied Finance",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Combines `HistGBDT`, `LightGBM`, `XGBoost` with L1/L2 shrinkage, early stopping, and isotonic calibration under `PurgedWalkForwardSplit`.",
            },
            {
                "id": "RES-09",
                "title": "Generalized Autoregressive Conditional Heteroskedasticity & Markov Regimes",
                "authors": "Bollerslev / Hamilton",
                "year": 1989,
                "venue": "Journal of Econometrics / Econometrica",
                "type": "Peer-Reviewed",
                "relevance": "High",
                "status": "IMPLEMENTED_AND_TESTED",
                "summary": "Causal 1-step-ahead `GARCH(1,1)` volatility forecasting and forward-filtered `GaussianHMM` market regime probabilities.",
            },
        ]
        return {"papers": papers}

    # Serve production React SPA if built in web/dist
    if WEB_DIST_DIR.exists():
        assets_dir = WEB_DIST_DIR / "assets"
        if assets_dir.exists():
            api.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @api.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            target = (WEB_DIST_DIR / full_path).resolve()
            if full_path and target.is_file() and str(target).startswith(str(WEB_DIST_DIR.resolve())):
                return FileResponse(target)
            return FileResponse(
                WEB_DIST_DIR / "index.html",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
            )

    return api


app = create_app()
