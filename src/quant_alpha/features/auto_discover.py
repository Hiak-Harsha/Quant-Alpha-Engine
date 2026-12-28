"""Deterministic automated causal factor discovery engine (mini RD-Agent loop)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant_alpha.config import DATA_CACHE_DIR, ensure_directories


def default_discovered_db_path() -> Path:
    ensure_directories()
    return DATA_CACHE_DIR / "discovered_factors.db"


def _safe_spearman(x: np.ndarray, y: np.ndarray, min_obs: int = 6) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < min_obs or np.std(x[mask]) < 1e-10 or np.std(y[mask]) < 1e-10:
        return 0.0
    corr, _ = spearmanr(x[mask], y[mask])
    return float(corr) if np.isfinite(corr) else 0.0


def _evaluate_candidate_factor(
    df: pd.DataFrame,
    values: pd.Series,
    target_col: str = "target_vol_norm_ret",
    min_abs_ic: float = 0.015,
    min_ic_ir: float = 0.15,
    min_sign_consistency: float = 55.0,
) -> Dict[str, Any]:
    """Evaluate a strictly causal candidate factor by cross-sectional/rolling Rank IC, IC IR, and turnover."""
    work = pd.DataFrame(
        {
            "Timestamp": df["Timestamp"].values,
            "ticker": df["ticker"].values,
            "val": pd.to_numeric(values, errors="coerce").to_numpy(dtype=float),
            "tgt": pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float),
        }
    ).dropna()

    if len(work) < 100:
        return {
            "mean_ic": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "sign_consistency_pct": 0.0,
            "turnover_proxy": 1.0,
            "n_periods": 0,
            "accepted": False,
            "reason": "Insufficient finite rows (<100)",
        }

    # Compute per-date cross-sectional Spearman IC when >= 6 assets exist; else rolling chunk IC
    n_unique_tickers = int(work["ticker"].nunique())
    ics: List[float] = []
    if n_unique_tickers >= 6:
        for _, grp in work.groupby("Timestamp", sort=True):
            if len(grp) >= 6:
                ics.append(_safe_spearman(grp["val"].to_numpy(), grp["tgt"].to_numpy(), min_obs=6))
    else:
        work_sorted = work.sort_values("Timestamp")
        chunk_size = max(40, len(work_sorted) // 10)
        for start in range(0, len(work_sorted) - chunk_size + 1, chunk_size):
            chunk = work_sorted.iloc[start : start + chunk_size]
            ics.append(_safe_spearman(chunk["val"].to_numpy(), chunk["tgt"].to_numpy(), min_obs=25))

    ic_arr = np.array([c for c in ics if np.isfinite(c)], dtype=float)
    if len(ic_arr) < 5:
        return {
            "mean_ic": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "sign_consistency_pct": 0.0,
            "turnover_proxy": 1.0,
            "n_periods": int(len(ic_arr)),
            "accepted": False,
            "reason": "Insufficient evaluation periods (<5)",
        }

    mean_ic = float(np.mean(ic_arr))
    ic_std = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
    ic_ir = mean_ic / ic_std if ic_std > 1e-8 else 0.0
    dominant_sign = 1.0 if mean_ic >= 0 else -1.0
    sign_cons = float(np.mean((np.sign(ic_arr) == dominant_sign)) * 100.0)

    # Lag-1 autocorrelation turnover proxy within each ticker
    auto_corrs = []
    for _, grp in work.sort_values(["ticker", "Timestamp"]).groupby("ticker"):
        s = grp["val"].to_numpy()
        if len(s) >= 20 and np.std(s[:-1]) > 1e-10 and np.std(s[1:]) > 1e-10:
            c = np.corrcoef(s[:-1], s[1:])[0, 1]
            if np.isfinite(c):
                auto_corrs.append(float(c))
    mean_ac = float(np.mean(auto_corrs)) if auto_corrs else 0.0
    turnover_proxy = float(np.clip(1.0 - mean_ac, 0.0, 2.0))

    reasons: List[str] = []
    if abs(mean_ic) < min_abs_ic:
        reasons.append(f"|IC|={abs(mean_ic):.4f} < {min_abs_ic:.4f}")
    if abs(ic_ir) < min_ic_ir:
        reasons.append(f"|IC_IR|={abs(ic_ir):.3f} < {min_ic_ir:.3f}")
    if sign_cons < min_sign_consistency:
        reasons.append(f"sign_cons={sign_cons:.1f}% < {min_sign_consistency:.1f}%")

    accepted = len(reasons) == 0
    return {
        "mean_ic": round(mean_ic, 4),
        "ic_std": round(ic_std, 4),
        "ic_ir": round(ic_ir, 3),
        "sign_consistency_pct": round(sign_cons, 1),
        "turnover_proxy": round(turnover_proxy, 3),
        "n_periods": int(len(ic_arr)),
        "accepted": accepted,
        "reason": "PASSED_FACTOR_GATE" if accepted else "; ".join(reasons),
    }


def _build_candidate_specs(columns: List[str]) -> List[Tuple[str, str, Any]]:
    """Generate deterministic causal candidate factor expressions from available panel columns."""
    col_set = set(columns)
    specs: List[Tuple[str, str, Any]] = []

    def _add(name: str, formula: str, fn: Any) -> None:
        specs.append((name, formula, fn))

    if {"ret_5", "ret_21"}.issubset(col_set):
        _add("auto_mom_accel_5_21", "ret_5 - (ret_21 / 4.2)", lambda d: d["ret_5"] - (d["ret_21"] / 4.2))
    if {"ret_1", "ret_5"}.issubset(col_set):
        _add("auto_short_rev_1_5", "-(ret_1) - 0.5 * ret_5", lambda d: -d["ret_1"] - 0.5 * d["ret_5"])
    if {"ret_21", "rv_21"}.issubset(col_set):
        _add("auto_sharpe_mom_21", "ret_21 / (rv_21 + 1e-4)", lambda d: d["ret_21"] / (d["rv_21"].abs() + 1e-4))
    if {"ret_5", "rv_21"}.issubset(col_set):
        _add("auto_vol_adj_rev_5", "-ret_5 / (rv_21 + 1e-4)", lambda d: -d["ret_5"] / (d["rv_21"].abs() + 1e-4))
    if {"ofi_clv_vol_5", "vwap_dev_20"}.issubset(col_set):
        _add("auto_ofi_vwap_div", "ofi_clv_vol_5 - vwap_dev_20", lambda d: d["ofi_clv_vol_5"] - d["vwap_dev_20"])
    if {"ofi_clv_vol_20", "amihud_illiq_20"}.issubset(col_set):
        _add(
            "auto_liq_weighted_ofi",
            "ofi_clv_vol_20 / (1 + abs(amihud_illiq_20))",
            lambda d: d["ofi_clv_vol_20"] / (1.0 + d["amihud_illiq_20"].abs()),
        )
    if {"rsi_14", "rv_21"}.issubset(col_set):
        _add("auto_rsi_vol_rev", "(50 - rsi_14) / (rv_21 + 0.05)", lambda d: (50.0 - d["rsi_14"]) / (d["rv_21"].abs() + 0.05))
    if {"cs_rank_ret21", "cs_rank_ret1"}.issubset(col_set):
        _add("auto_cs_trend_pullback", "cs_rank_ret21 - cs_rank_ret1", lambda d: d["cs_rank_ret21"] - d["cs_rank_ret1"])
    if {"india_vix_z21", "ret_5"}.issubset(col_set):
        _add("auto_vix_panic_rev", "india_vix_z21 * (-ret_5)", lambda d: d["india_vix_z21"] * (-d["ret_5"]))
    if {"hurst_proxy_63", "ret_21"}.issubset(col_set):
        _add(
            "auto_regime_mom_hurst",
            "(hurst_proxy_63 - 0.5) * ret_21",
            lambda d: (d["hurst_proxy_63"] - 0.5) * d["ret_21"],
        )

    return specs


def discover_and_log_factors(
    panel_df: pd.DataFrame,
    horizon: str = "next_day",
    target_col: str = "target_vol_norm_ret",
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run causal factor discovery, score all candidates honestly, and persist accepted & rejected entries."""
    if panel_df is None or panel_df.empty or target_col not in panel_df.columns:
        return {"horizon": horizon, "evaluated": 0, "accepted": 0, "factors": []}

    specs = _build_candidate_specs(list(panel_df.columns))
    results: List[Dict[str, Any]] = []
    for name, formula, fn in specs:
        try:
            vals = fn(panel_df)
            metrics = _evaluate_candidate_factor(panel_df, vals, target_col=target_col)
            results.append({"name": name, "formula": formula, "horizon": horizon, **metrics})
        except Exception as exc:
            results.append(
                {
                    "name": name,
                    "formula": formula,
                    "horizon": horizon,
                    "mean_ic": 0.0,
                    "ic_std": 0.0,
                    "ic_ir": 0.0,
                    "sign_consistency_pct": 0.0,
                    "turnover_proxy": 1.0,
                    "n_periods": 0,
                    "accepted": False,
                    "reason": f"Computation error: {exc}",
                }
            )

    results.sort(key=lambda r: abs(float(r.get("ic_ir", 0.0))), reverse=True)
    path = Path(db_path) if db_path else default_discovered_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS discovered_factors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                horizon TEXT NOT NULL,
                name TEXT NOT NULL,
                formula TEXT NOT NULL,
                mean_ic REAL,
                ic_std REAL,
                ic_ir REAL,
                sign_consistency_pct REAL,
                turnover_proxy REAL,
                n_periods INTEGER,
                accepted INTEGER NOT NULL,
                reason TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO discovered_factors (
                ts, horizon, name, formula, mean_ic, ic_std, ic_ir,
                sign_consistency_pct, turnover_proxy, n_periods, accepted, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    now_ts,
                    r["horizon"],
                    r["name"],
                    r["formula"],
                    float(r["mean_ic"]),
                    float(r["ic_std"]),
                    float(r["ic_ir"]),
                    float(r["sign_consistency_pct"]),
                    float(r["turnover_proxy"]),
                    int(r["n_periods"]),
                    1 if r["accepted"] else 0,
                    str(r["reason"]),
                )
                for r in results
            ],
        )

    return {
        "horizon": horizon,
        "evaluated": len(results),
        "accepted": sum(1 for r in results if r["accepted"]),
        "factors": results,
    }


def list_discovered_factors(
    horizon: Optional[str] = None,
    limit: int = 50,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return recently evaluated (accepted and rejected) discovered factors from SQLite."""
    path = Path(db_path) if db_path else default_discovered_db_path()
    if not path.exists():
        return []
    safe_limit = max(1, min(int(limit), 500))
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        if horizon:
            rows = conn.execute(
                "SELECT * FROM discovered_factors WHERE horizon = ? ORDER BY ts DESC, ABS(ic_ir) DESC LIMIT ?",
                (str(horizon), safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM discovered_factors ORDER BY ts DESC, ABS(ic_ir) DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
    return [dict(r) for r in rows]
