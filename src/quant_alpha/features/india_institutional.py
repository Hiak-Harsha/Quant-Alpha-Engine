"""Causal India institutional, derivatives-proxy, and corporate-action split-sanitization features."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def sanitize_unadjusted_splits(df: pd.DataFrame, jump_ratio_threshold: float = 1.8) -> pd.DataFrame:
    """Backward-adjust obvious unadjusted split/face-value jumps (e.g. >80% single-bar ratio).

    For example, Yahoo Finance's GOLDBEES.NS history has an unadjusted 100:1 jump
    on 2019-12-23 (0.3355 -> 33.65). Backward-adjusting pre-split OHLCV prices
    preserves exact recent prices while eliminating artificial 9,900% return spikes.
    """
    if df is None or df.empty or "Close" not in df.columns or len(df) < 5:
        return df

    out = df.copy()
    close = out["Close"].astype(float)
    prev_close = close.shift(1)
    ratio = (close / prev_close.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)

    # Detect extreme discontinuous jumps: ratio >= threshold or ratio <= 1/threshold
    # where volume/range or step-change persists rather than reverting immediately.
    adj_cum = np.ones(len(out), dtype=float)
    r_vals = ratio.to_numpy(dtype=float)
    c_vals = close.to_numpy(dtype=float)

    for i in range(len(out) - 1, 0, -1):
        r = r_vals[i]
        if not np.isfinite(r) or r <= 0.0:
            continue
        if r >= jump_ratio_threshold or r <= (1.0 / jump_ratio_threshold):
            # Confirm it's a persistent level shift (median of next 3 bars stays near c_vals[i])
            post_end = min(len(out), i + 3)
            post_med = float(np.nanmedian(c_vals[i:post_end]))
            pre_start = max(0, i - 3)
            pre_med = float(np.nanmedian(c_vals[pre_start:i]))
            if pre_med > 0 and abs(post_med / pre_med - r) / max(r, 1e-6) < 0.35:
                adj_cum[:i] *= r

    if np.any(adj_cum != 1.0):
        for col in ("Open", "High", "Low", "Close"):
            if col in out.columns:
                out[col] = out[col].astype(float) * adj_cum
        if "Volume" in out.columns:
            out["Volume"] = out["Volume"].astype(float) / np.where(adj_cum > 0, adj_cum, 1.0)
    return out


def _first_non_empty(ohlcv_map: Dict[str, pd.DataFrame], *keys: str) -> Optional[pd.DataFrame]:
    for k in keys:
        df = ohlcv_map.get(k)
        if df is not None and not df.empty:
            return df
    return None


def compute_india_institutional_features(
    target_df: pd.DataFrame,
    ohlcv_map: Dict[str, pd.DataFrame],
    macro_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute strictly causal India VIX, FII/USDINR flow, PCR-skew, and breadth proxies."""
    idx = target_df.index
    feat = pd.DataFrame(index=idx)

    # 1. India VIX level, momentum & z-score (options implied-vol & fear regime)
    vix_df = ohlcv_map.get("^INDIAVIX")
    if vix_df is not None and not vix_df.empty and "Close" in vix_df.columns:
        vix = vix_df["Close"].astype(float).reindex(idx, method="ffill")
        vix_mean_21 = vix.rolling(21, min_periods=5).mean()
        vix_std_21 = vix.rolling(21, min_periods=5).std().replace(0.0, np.nan)
        feat["india_vix_level"] = vix
        feat["india_vix_chg_5"] = vix.pct_change(5)
        feat["india_vix_z21"] = (vix - vix_mean_21) / vix_std_21
    else:
        feat["india_vix_level"] = np.nan
        feat["india_vix_chg_5"] = 0.0
        feat["india_vix_z21"] = 0.0

    # 2. FII / Foreign Capital Flow Proxy via USD/INR & Nifty relative strength
    usdinr_df = ohlcv_map.get("USDINR=X")
    nifty_df = _first_non_empty(ohlcv_map, "^NSEI", "NIFTYBEES.NS")
    if usdinr_df is not None and not usdinr_df.empty and "Close" in usdinr_df.columns:
        fx = usdinr_df["Close"].astype(float).reindex(idx, method="ffill")
        fx_ret_5 = fx.pct_change(5)
        fx_ret_21 = fx.pct_change(21)
        # INR appreciation (negative USDINR return) + Nifty outperformance signals FII inflows
        if nifty_df is not None and not nifty_df.empty and "Close" in nifty_df.columns:
            nf = nifty_df["Close"].astype(float).reindex(idx, method="ffill")
            feat["india_fii_flow_proxy_5"] = nf.pct_change(5) - fx_ret_5
            feat["india_fii_flow_proxy_21"] = nf.pct_change(21) - fx_ret_21
        else:
            feat["india_fii_flow_proxy_5"] = -fx_ret_5
            feat["india_fii_flow_proxy_21"] = -fx_ret_21
    else:
        feat["india_fii_flow_proxy_5"] = 0.0
        feat["india_fii_flow_proxy_21"] = 0.0

    # 3. Options Put-Call / Risk-Appetite Skew Proxy (Nifty vs Gold + BankNifty breadth)
    bank_df = _first_non_empty(ohlcv_map, "^NSEBANK", "BANKBEES.NS")
    gold_df = _first_non_empty(ohlcv_map, "GOLDBEES.NS", "GLD")
    if (
        nifty_df is not None
        and not nifty_df.empty
        and bank_df is not None
        and not bank_df.empty
    ):
        nf = nifty_df["Close"].astype(float).reindex(idx, method="ffill")
        bk = bank_df["Close"].astype(float).reindex(idx, method="ffill")
        feat["india_breadth_momentum_10"] = bk.pct_change(10) - nf.pct_change(10)
    else:
        feat["india_breadth_momentum_10"] = 0.0

    if (
        nifty_df is not None
        and not nifty_df.empty
        and gold_df is not None
        and not gold_df.empty
    ):
        nf = nifty_df["Close"].astype(float).reindex(idx, method="ffill")
        gd = gold_df["Close"].astype(float).reindex(idx, method="ffill")
        feat["india_risk_appetite_21"] = nf.pct_change(21) - gd.pct_change(21)
    else:
        feat["india_risk_appetite_21"] = 0.0

    return feat.replace([np.inf, -np.inf], np.nan)


def _compute_option_chain_metrics(records: Dict[str, object]) -> Dict[str, object]:
    """Compute PCR (OI & Volume), Max Pain strike, and ATM IV skew from NSE option-chain records."""
    data = records.get("data") if isinstance(records, dict) else None
    underlying = float(records.get("underlyingValue") or 0.0) if isinstance(records, dict) else 0.0
    if not isinstance(data, list) or not data:
        return {"available": False, "error": "Empty option chain rows"}

    total_ce_oi = 0.0
    total_pe_oi = 0.0
    total_ce_vol = 0.0
    total_pe_vol = 0.0
    strikes: list[tuple[float, float, float, float, float]] = []

    for row in data:
        if not isinstance(row, dict):
            continue
        strike = float(row.get("strikePrice") or 0.0)
        ce = row.get("CE") if isinstance(row.get("CE"), dict) else {}
        pe = row.get("PE") if isinstance(row.get("PE"), dict) else {}
        ce_oi = float(ce.get("openInterest") or 0.0)
        pe_oi = float(pe.get("openInterest") or 0.0)
        ce_vol = float(ce.get("totalTradedVolume") or 0.0)
        pe_vol = float(pe.get("totalTradedVolume") or 0.0)
        ce_iv = float(ce.get("impliedVolatility") or 0.0)
        pe_iv = float(pe.get("impliedVolatility") or 0.0)
        total_ce_oi += ce_oi
        total_pe_oi += pe_oi
        total_ce_vol += ce_vol
        total_pe_vol += pe_vol
        if strike > 0:
            strikes.append((strike, ce_oi, pe_oi, ce_iv, pe_iv))

    pcr_oi = round(total_pe_oi / total_ce_oi, 4) if total_ce_oi > 0 else 0.0
    pcr_vol = round(total_pe_vol / total_ce_vol, 4) if total_ce_vol > 0 else 0.0

    # Max pain: strike minimizing total intrinsic payout to option holders
    max_pain = 0.0
    if strikes:
        best_pain = float("inf")
        for s_cand, _, _, _, _ in strikes:
            pain = 0.0
            for s, ce_oi, pe_oi, _, _ in strikes:
                if s_cand > s:
                    pain += (s_cand - s) * ce_oi
                elif s_cand < s:
                    pain += (s - s_cand) * pe_oi
            if pain < best_pain:
                best_pain = pain
                max_pain = s_cand

    atm_iv_skew = 0.0
    if strikes and underlying > 0:
        atm = min(strikes, key=lambda x: abs(x[0] - underlying))
        atm_iv_skew = round(atm[4] - atm[3], 2)

    return {
        "available": True,
        "underlying_value": round(underlying, 2),
        "pcr_oi": pcr_oi,
        "pcr_volume": pcr_vol,
        "max_pain_strike": max_pain,
        "atm_iv_skew": atm_iv_skew,
        "total_call_oi": total_ce_oi,
        "total_put_oi": total_pe_oi,
    }


def fetch_nse_option_chain_summary(symbol: str = "NIFTY", timeout: int = 8) -> Dict[str, object]:
    """Fetch live NSE Option Chain summary (PCR, Max Pain, ATM IV skew) via v3 API with fallback."""
    sym = str(symbol or "NIFTY").strip().upper()
    try:
        import requests

        sess = requests.Session()
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com/option-chain",
        }
        sess.get("https://www.nseindia.com", headers=headers, timeout=timeout)
        is_index = sym in {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
        oc_type = "Indices" if is_index else "Equities"

        records: Dict[str, object] = {}
        expiry_used = ""

        # Primary: NSE Option Chain v3 (contract-info -> nearest expiry)
        ci_resp = sess.get(
            f"https://www.nseindia.com/api/option-chain-contract-info?symbol={sym}",
            headers=headers,
            timeout=timeout,
        )
        if ci_resp.status_code == 200:
            expiries = ci_resp.json().get("expiryDates") or []
            if expiries:
                expiry_used = str(expiries[0])
                v3_resp = sess.get(
                    f"https://www.nseindia.com/api/option-chain-v3?type={oc_type}&symbol={sym}&expiry={expiry_used}",
                    headers=headers,
                    timeout=timeout,
                )
                if v3_resp.status_code == 200:
                    records = v3_resp.json().get("records") or {}

        # Fallback: legacy endpoint (in case NSE restores/mirrors it)
        if not records:
            endpoint = (
                f"https://www.nseindia.com/api/option-chain-indices?symbol={sym}"
                if is_index
                else f"https://www.nseindia.com/api/option-chain-equities?symbol={sym}"
            )
            resp = sess.get(endpoint, headers=headers, timeout=timeout)
            resp.raise_for_status()
            records = resp.json().get("records") or {}

        metrics = _compute_option_chain_metrics(records)
        if expiry_used:
            metrics["expiry_date"] = expiry_used
        return {"symbol": sym, **metrics}
    except Exception as exc:
        return {"symbol": sym, "available": False, "error": str(exc)}


def fetch_nse_fii_dii_flows(timeout: int = 8) -> Dict[str, object]:
    """Fetch latest daily FII/DII cash net activity from NSE with graceful fallback."""
    try:
        import requests

        sess = requests.Session()
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com/reports/fii-dii",
        }
        sess.get("https://www.nseindia.com", headers=headers, timeout=timeout)
        resp = sess.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=headers, timeout=timeout)
        resp.raise_for_status()
        rows = resp.json()
        return {"available": True, "rows": rows if isinstance(rows, list) else []}
    except Exception as exc:
        return {"available": False, "rows": [], "error": str(exc)}


def _default_derivatives_db_path():
    from quant_alpha.config import DATA_CACHE_DIR

    return DATA_CACHE_DIR / "india_derivatives.db"


def record_india_derivatives_snapshot(
    symbol: str,
    metrics: Dict[str, object],
    db_path=None,
) -> bool:
    """Persist an NSE Option Chain summary snapshot into SQLite for historical analysis."""
    import sqlite3
    import time

    if not metrics or not metrics.get("available"):
        return False

    path = db_path or _default_derivatives_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS derivatives_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                symbol TEXT NOT NULL,
                underlying_value REAL,
                pcr_oi REAL,
                pcr_volume REAL,
                max_pain_strike REAL,
                atm_iv_skew REAL,
                total_call_oi REAL,
                total_put_oi REAL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO derivatives_history (
                ts, symbol, underlying_value, pcr_oi, pcr_volume,
                max_pain_strike, atm_iv_skew, total_call_oi, total_put_oi
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                float(metrics.get("ts") or time.time()),
                str(symbol or "NIFTY").upper(),
                float(metrics.get("underlying_value") or 0.0),
                float(metrics.get("pcr_oi") or 0.0),
                float(metrics.get("pcr_volume") or 0.0),
                float(metrics.get("max_pain_strike") or 0.0),
                float(metrics.get("atm_iv_skew") or 0.0),
                float(metrics.get("total_call_oi") or 0.0),
                float(metrics.get("total_put_oi") or 0.0),
            ),
        )
    return True


def get_india_derivatives_history(symbol: str = "NIFTY", limit: int = 100, db_path=None) -> list[Dict[str, object]]:
    """Return the most recent persisted NSE Option Chain snapshots."""
    import sqlite3

    path = db_path or _default_derivatives_db_path()
    if not path.exists():
        return []
    safe_limit = max(1, min(int(limit), 1000))
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM derivatives_history WHERE symbol = ? ORDER BY ts DESC LIMIT ?",
            (str(symbol or "NIFTY").upper(), safe_limit),
        ).fetchall()
    return [dict(r) for r in rows]
