"""Dedicated causal overnight opening-gap predictor: Open[t+1] / Close[t] - 1."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _build_gap_features(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    o = ohlcv_df["Open"].astype(float)
    h = ohlcv_df["High"].astype(float)
    low = ohlcv_df["Low"].astype(float)
    c = ohlcv_df["Close"].astype(float)
    prev_c = c.shift(1)

    feat = pd.DataFrame(index=ohlcv_df.index)
    feat["prev_gap"] = ((o / prev_c.replace(0.0, np.nan)) - 1.0).clip(-0.15, 0.15)
    feat["intraday_ret"] = ((c / o.replace(0.0, np.nan)) - 1.0).clip(-0.15, 0.15)
    feat["ret_1"] = c.pct_change(1).clip(-0.15, 0.15)
    feat["ret_3"] = c.pct_change(3).clip(-0.25, 0.25)
    feat["ret_5"] = c.pct_change(5).clip(-0.30, 0.30)
    feat["clv"] = ((c - low) - (h - c)) / (h - low).replace(0.0, np.nan)
    feat["hl_range"] = (h - low) / c.replace(0.0, np.nan)
    feat["vol_10"] = feat["ret_1"].rolling(10, min_periods=5).std()
    return feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def predict_next_opening_gap(ohlcv_df: pd.DataFrame, ticker: str = "") -> Dict[str, Any]:
    """Train a strictly causal Ridge model on history and predict tomorrow's Open vs today's Close."""
    if ohlcv_df is None or len(ohlcv_df) < 60:
        return {
            "ticker": ticker,
            "available": False,
            "error": "Need at least 60 daily bars to predict overnight opening gap.",
        }

    feats = _build_gap_features(ohlcv_df)
    close = ohlcv_df["Close"].astype(float)
    next_open = ohlcv_df["Open"].astype(float).shift(-1)
    target = ((next_open / close.replace(0.0, np.nan)) - 1.0).clip(-0.12, 0.12)

    valid_mask = target.notna()
    X_all = feats.loc[valid_mask].to_numpy(dtype=float)
    y_all = target.loc[valid_mask].to_numpy(dtype=float)
    if len(X_all) < 50:
        return {"ticker": ticker, "available": False, "error": "Insufficient valid gap history."}

    # Strict chronological 80/20 out-of-sample evaluation
    split = int(len(X_all) * 0.8)
    eval_model = Ridge(alpha=25.0).fit(X_all[:split], y_all[:split])
    y_pred_oos = eval_model.predict(X_all[split:])
    y_true_oos = y_all[split:]
    oos_mae_pct = float(np.mean(np.abs(y_true_oos - y_pred_oos)) * 100.0)
    oos_dir_acc = float(np.mean(np.sign(y_pred_oos) == np.sign(y_true_oos)) * 100.0)

    # Fit on full labeled history for live next-open prediction
    final_model = Ridge(alpha=25.0).fit(X_all, y_all)
    x_live = feats.iloc[[-1]].to_numpy(dtype=float)
    pred_gap = float(np.clip(final_model.predict(x_live)[0], -0.10, 0.10))
    last_close = float(close.iloc[-1])
    pred_open = last_close * (1.0 + pred_gap)
    gap_std = float(np.std(y_true_oos)) * 100.0

    direction = "GAP UP" if pred_gap > 0.0005 else ("GAP DOWN" if pred_gap < -0.0005 else "FLAT OPEN")
    return {
        "ticker": ticker,
        "available": True,
        "last_close": round(last_close, 4),
        "predicted_open": round(pred_open, 4),
        "predicted_gap_pct": round(pred_gap * 100.0, 3),
        "gap_band_low_open": round(last_close * (1.0 + pred_gap - gap_std / 100.0), 4),
        "gap_band_high_open": round(last_close * (1.0 + pred_gap + gap_std / 100.0), 4),
        "direction": direction,
        "oos_direction_acc_pct": round(oos_dir_acc, 2),
        "oos_mae_pct": round(oos_mae_pct, 3),
        "train_bars": int(len(X_all)),
    }
