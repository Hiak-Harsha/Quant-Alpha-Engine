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
