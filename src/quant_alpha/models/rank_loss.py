"""Rank-aware portfolio optimization utilities (2026 StockMamba-inspired U-shaped weighting)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rank_position_weights(
    y: np.ndarray,
    timestamps: pd.Series | np.ndarray,
    tail_boost: float = 2.0,
    min_weight: float = 0.5,
) -> np.ndarray:
    """Compute U-shaped per-date cross-sectional sample weights emphasizing head & tail stocks.

    In equity portfolios, alpha and P&L come primarily from the top and bottom ranked stocks
    while the middle deciles are dominated by noise. Weights are normalized per date so every
    trading session contributes equally and never leaks future dates.
    """
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)
    weights = np.ones(n, dtype=float)
    if n == 0:
        return weights

    ts_arr = np.asarray(timestamps)
    df_tmp = pd.DataFrame({"ts": ts_arr, "y": y_arr, "pos": np.arange(n)})
    for _, grp in df_tmp.groupby("ts", sort=False):
        idxs = grp["pos"].to_numpy()
        vals = grp["y"].to_numpy(dtype=float)
        valid = np.isfinite(vals)
        if valid.sum() < 4:
            continue
        m = int(valid.sum())
        ranks01 = (pd.Series(vals[valid]).rank(method="average").to_numpy() - 1.0) / float(max(m - 1, 1))
        # Exact symmetric distance from median: 0.0 at middle, 1.0 at both extremes
        dist_from_mid = 2.0 * np.abs(ranks01 - 0.5)
        w = min_weight + tail_boost * (dist_from_mid ** 2)
        w = w / max(np.mean(w), 1e-8)
        weights[idxs[valid]] = w
    return np.clip(weights, 0.1, 10.0)


def compute_top_bottom_spread(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.Series | np.ndarray,
    quantile: float = 0.2,
    min_cross_section: int = 10,
) -> dict[str, float]:
    """Measure average per-date Top-Q minus Bottom-Q realized return spread & hit rate."""
    q = float(np.clip(quantile, 0.05, 0.4))
    df_tmp = pd.DataFrame({"ts": np.asarray(timestamps), "y": np.asarray(y_true, dtype=float), "p": np.asarray(y_pred, dtype=float)})
    spreads: list[float] = []
    for _, grp in df_tmp.groupby("ts", sort=False):
        sub = grp.dropna(subset=["y", "p"])
        if len(sub) < min_cross_section:
            continue
        k = max(1, int(round(len(sub) * q)))
        ordered = sub.sort_values("p")
        bot = float(ordered["y"].iloc[:k].mean())
        top = float(ordered["y"].iloc[-k:].mean())
        spreads.append(top - bot)
    if not spreads:
        return {"mean_spread": 0.0, "positive_date_pct": 0.0, "n_dates": 0.0}
    arr = np.asarray(spreads, dtype=float)
    return {
        "mean_spread": round(float(np.mean(arr)), 6),
        "positive_date_pct": round(float(np.mean(arr > 0.0) * 100.0), 2),
        "n_dates": float(len(arr)),
    }
