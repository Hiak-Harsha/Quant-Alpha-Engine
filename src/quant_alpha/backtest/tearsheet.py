"""Institutional quant signal tearsheet: Q1..Q5 buckets, Q5-Q1 spread, rolling IC & CVaR."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant_alpha.config import ARTIFACTS_DIR


def compute_quantile_buckets(
    df: pd.DataFrame,
    pred_col: str = "pred_ret_ensemble",
    ret_col: str = "target_fwd_ret",
    n_quantiles: int = 5,
    bars_per_year: int = 252,
) -> Dict[str, Any]:
    """Compute per-quantile forward return monotonicity and Q5-Q1 long-short spread."""
    if df is None or df.empty or pred_col not in df.columns or ret_col not in df.columns:
        return {"buckets": [], "long_short_spread_pct": 0.0, "monotonic": False}

    work = df[[pred_col, ret_col]].copy()
    work[pred_col] = pd.to_numeric(work[pred_col], errors="coerce")
    work[ret_col] = pd.to_numeric(work[ret_col], errors="coerce")
    work = work.dropna()
    if len(work) < n_quantiles * 10:
        return {"buckets": [], "long_short_spread_pct": 0.0, "monotonic": False}

    try:
        work["q"] = pd.qcut(work[pred_col].rank(method="first"), q=n_quantiles, labels=False) + 1
    except ValueError:
        return {"buckets": [], "long_short_spread_pct": 0.0, "monotonic": False}

    buckets: List[Dict[str, Any]] = []
    mean_rets: List[float] = []
    for q in range(1, n_quantiles + 1):
        sub = work[work["q"] == q][ret_col].to_numpy(dtype=float)
        mean_r = float(np.mean(sub))
        std_r = float(np.std(sub, ddof=1)) if len(sub) > 1 else 0.0
        sharpe = (mean_r / std_r) * np.sqrt(float(bars_per_year)) if std_r > 1e-10 else 0.0
        hit_pct = float(np.mean(sub > 0.0) * 100.0)
        mean_rets.append(mean_r)
        buckets.append(
            {
                "quantile": f"Q{q}",
                "count": int(len(sub)),
                "mean_ret_bps": round(mean_r * 10000.0, 2),
                "ann_ret_pct": round(mean_r * bars_per_year * 100.0, 2),
                "hit_rate_pct": round(hit_pct, 2),
                "sharpe": round(float(sharpe), 3),
            }
        )

    spread_bps = round((mean_rets[-1] - mean_rets[0]) * 10000.0, 2)
    monotonic = all(mean_rets[i] <= mean_rets[i + 1] for i in range(len(mean_rets) - 1))
    return {
        "buckets": buckets,
        "long_short_spread_bps": spread_bps,
        "long_short_ann_pct": round((mean_rets[-1] - mean_rets[0]) * bars_per_year * 100.0, 2),
        "monotonic": bool(monotonic),
    }


def compute_rolling_rank_ic(
    df: pd.DataFrame,
    pred_col: str = "pred_ret_ensemble",
    ret_col: str = "target_fwd_ret",
    ts_col: str = "Timestamp",
    window_dates: int = 63,
    max_points: int = 120,
) -> List[Dict[str, Any]]:
    """Compute rolling per-date cross-sectional Spearman Rank IC time series."""
    if df is None or df.empty or any(c not in df.columns for c in (pred_col, ret_col, ts_col)):
        return []

    work = df[[ts_col, pred_col, ret_col]].dropna().copy()
    work["date"] = pd.to_datetime(work[ts_col]).dt.strftime("%Y-%m-%d")

    daily_ics: List[tuple[str, float]] = []
    for dt, grp in work.groupby("date", sort=True):
        if len(grp) < 6:
            continue
        p = grp[pred_col].to_numpy(dtype=float)
        y = grp[ret_col].to_numpy(dtype=float)
        if np.std(p) < 1e-10 or np.std(y) < 1e-10:
            continue
        c, _ = spearmanr(y, p)
        if np.isfinite(c):
            daily_ics.append((str(dt), float(c)))

    if not daily_ics:
        return []

    s = pd.Series([v for _, v in daily_ics], index=[d for d, _ in daily_ics])
    roll = s.rolling(min(window_dates, max(5, len(s) // 4)), min_periods=5).mean().dropna()
    if len(roll) > max_points:
        step = max(1, len(roll) // max_points)
        roll = roll.iloc[::step]

    return [{"date": str(idx), "rolling_ic": round(float(val), 4)} for idx, val in roll.items()]


def compute_tail_risk_metrics(returns: np.ndarray) -> Dict[str, float]:
    """Compute empirical VaR 95%, CVaR (Expected Shortfall) 95% & 99%, and skewness/kurtosis."""
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 20:
        return {"var_95_pct": 0.0, "cvar_95_pct": 0.0, "cvar_99_pct": 0.0}
    q95 = float(np.quantile(arr, 0.05))
    q99 = float(np.quantile(arr, 0.01))
    tail95 = arr[arr <= q95]
    tail99 = arr[arr <= q99]
    return {
        "var_95_pct": round(q95 * 100.0, 3),
        "cvar_95_pct": round(float(np.mean(tail95)) * 100.0 if len(tail95) else q95 * 100.0, 3),
        "cvar_99_pct": round(float(np.mean(tail99)) * 100.0 if len(tail99) else q99 * 100.0, 3),
    }


def build_horizon_tearsheet(horizon: str = "next_day", ticker: str | None = None) -> Dict[str, Any]:
    """Load saved OOF predictions for a horizon (optionally sliced to one ticker) and compute tearsheet."""
    pq = ARTIFACTS_DIR / horizon / "oof_predictions.parquet"
    if not pq.exists():
        return {"horizon": horizon, "available": False, "reason": "No oof_predictions.parquet found."}

    df = pd.read_parquet(pq)
    available_tickers = (
        sorted(df["ticker"].dropna().astype(str).unique().tolist())
        if "ticker" in df.columns
        else []
    )
    t_filter = str(ticker).upper().strip() if ticker else ""
    if t_filter and "ticker" in df.columns:
        sub = df[df["ticker"].astype(str).str.upper() == t_filter]
        if sub.empty:
            return {
                "horizon": horizon,
                "ticker": t_filter,
                "available": False,
                "reason": f"Ticker '{t_filter}' is not in the saved '{horizon}' OOF artifact.",
                "available_tickers": available_tickers,
            }
        df = sub

    pred_col = "pred_ret_ensemble" if "pred_ret_ensemble" in df.columns else next(
        (c for c in df.columns if c.startswith("pred_ret_")), ""
    )
    if not pred_col or "target_fwd_ret" not in df.columns:
        return {"horizon": horizon, "available": False, "reason": "Required prediction columns missing."}

    bars_per_year = {"intraday": 252 * 6, "next_day": 252, "swing": 52, "longterm": 12}.get(horizon, 252)
    q_res = compute_quantile_buckets(df, pred_col=pred_col, ret_col="target_fwd_ret", bars_per_year=bars_per_year)
    roll_ic = compute_rolling_rank_ic(df, pred_col=pred_col, ret_col="target_fwd_ret") if not t_filter else []

    # Long-short daily proxy returns for tail risk (sign(pred) * ret)
    sig = np.sign(pd.to_numeric(df[pred_col], errors="coerce").fillna(0.0).to_numpy(dtype=float))
    rets = pd.to_numeric(df["target_fwd_ret"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    tail = compute_tail_risk_metrics(sig * rets)

    return {
        "horizon": horizon,
        "ticker": t_filter or None,
        "available": True,
        "n_rows": int(len(df)),
        "available_tickers": available_tickers,
        "quantiles": q_res,
        "rolling_ic": roll_ic,
        "tail_risk": tail,
    }
