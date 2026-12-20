"""Causal triple-barrier labeling & cost-cleared meta-labeling scorer (Lopez de Prado, 2018)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_triple_barrier_labels(
    close: pd.Series,
    volatility: pd.Series,
    horizon_bars: int = 5,
    pt_mult: float = 1.5,
    sl_mult: float = 1.0,
) -> pd.DataFrame:
    """Label each bar with which barrier is hit first: +1 (TP), -1 (SL), or 0 (time expiry)."""
    c = close.astype(float).to_numpy()
    v = np.clip(volatility.astype(float).fillna(0.015).to_numpy(), 1e-4, 0.25)
    n = len(c)
    labels = np.full(n, np.nan, dtype=float)
    hit_bars = np.full(n, np.nan, dtype=float)
    barrier_ret = np.full(n, np.nan, dtype=float)

    h = max(1, int(horizon_bars))
    for i in range(n - h):
        entry = c[i]
        if not np.isfinite(entry) or entry <= 0.0:
            continue
        upper = entry * (1.0 + pt_mult * v[i])
        lower = entry * (1.0 - sl_mult * v[i])
        outcome = 0.0
        steps = float(h)
        ret = (c[i + h] / entry) - 1.0
        for j in range(1, h + 1):
            px = c[i + j]
            if not np.isfinite(px):
                continue
            if px >= upper:
                outcome = 1.0
                steps = float(j)
                ret = (px / entry) - 1.0
                break
            if px <= lower:
                outcome = -1.0
                steps = float(j)
                ret = (px / entry) - 1.0
                break
        labels[i] = outcome
        hit_bars[i] = steps
        barrier_ret[i] = ret

    return pd.DataFrame(
        {
            "tb_label": labels,
            "tb_hit_bars": hit_bars,
            "tb_return": barrier_ret,
        },
        index=close.index,
    )


def compute_cost_cleared_meta_scores(
    pred_return_pct: np.ndarray,
    prob_up: np.ndarray,
    round_trip_cost_pct: float = 0.08,
    min_edge_multiple: float = 2.0,
) -> np.ndarray:
    """Return meta-conviction score in [0, 1] estimating probability trade clears cost hurdle."""
    pr = np.abs(np.nan_to_num(np.asarray(pred_return_pct, dtype=float), nan=0.0))
    pu = np.nan_to_num(np.asarray(prob_up, dtype=float), nan=0.5)
    hurdle = max(1e-4, float(round_trip_cost_pct) * float(min_edge_multiple))
    edge_ratio = pr / hurdle
    prob_conf = np.clip(np.abs(pu - 0.5) * 4.0, 0.0, 1.0)
    # Logistic squash around edge_ratio == 1.0 blended with directional probability confidence
    cost_prob = 1.0 / (1.0 + np.exp(-2.2 * (edge_ratio - 1.0)))
    return np.clip(0.65 * cost_prob + 0.35 * prob_conf, 0.0, 1.0)
