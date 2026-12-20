"""Daily drawdown kill-switch, webhook alerts, and transaction cost analysis (TCA)."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional

import pandas as pd


def evaluate_daily_kill_switch(
    starting_cash: float,
    total_equity: float,
    max_daily_drawdown_pct: float = 2.0,
) -> Dict[str, Any]:
    """Check whether account equity breached the configured drawdown kill-switch limit."""
    base = max(1.0, float(starting_cash))
    eq = float(total_equity)
    dd_pct = ((eq - base) / base) * 100.0
    limit = -abs(float(max_daily_drawdown_pct))
    triggered = dd_pct <= limit
    return {
        "triggered": triggered,
        "drawdown_pct": round(dd_pct, 3),
        "limit_pct": round(limit, 3),
        "starting_cash": round(base, 2),
        "total_equity": round(eq, 2),
        "action": "PAUSE_TRADING" if triggered else "OK",
    }


def send_webhook_alert(title: str, message: str, webhook_url: Optional[str] = None) -> bool:
    """Send an optional JSON alert payload to Slack/Discord/custom webhook."""
    url = (webhook_url or os.getenv("ALERT_WEBHOOK_URL") or "").strip()
    if not url:
        return False
    payload = json.dumps({"text": f"[{title}] {message}", "content": f"**{title}** — {message}"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "QuantAlphaEngine/0.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5):
            return True
    except Exception:
        return False


def compute_execution_tca(orders_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Compute Transaction Cost Analysis (slippage & fees in bps) across executed orders."""
    if orders_df is None or orders_df.empty:
        return {
            "order_count": 0,
            "avg_fee_bps": 0.0,
            "total_fees": 0.0,
            "total_notional": 0.0,
            "orders": [],
        }

    df = orders_df.copy()
    if "status" in df.columns:
        df = df[df["status"].isin(["FILLED", "ROUTED", "EXECUTED", "COMPLETED"]) | df["status"].isna()]
    if df.empty:
        return {
            "order_count": 0,
            "avg_fee_bps": 0.0,
            "total_fees": 0.0,
            "total_notional": 0.0,
            "orders": [],
        }

    rows: List[Dict[str, Any]] = []
    tot_notional = 0.0
    tot_fees = 0.0
    for _, r in df.iterrows():
        qty = float(r.get("qty") or r.get("quantity") or 0.0)
        price = float(r.get("fill_price") or r.get("price") or 0.0)
        notional = abs(qty * price)
        fee = float(r.get("fee") or r.get("total_fee") or r.get("fees") or 0.0)
        fee_bps = (fee / notional * 10000.0) if notional > 0 else 0.0
        tot_notional += notional
        tot_fees += fee
        rows.append(
            {
                "ticker": str(r.get("ticker", "")),
                "side": str(r.get("side", "")),
                "qty": qty,
                "fill_price": round(price, 4),
                "notional": round(notional, 2),
                "fee": round(fee, 2),
                "fee_bps": round(fee_bps, 2),
            }
        )

    avg_bps = (tot_fees / tot_notional * 10000.0) if tot_notional > 0 else 0.0
    return {
        "order_count": len(rows),
        "avg_fee_bps": round(avg_bps, 2),
        "total_fees": round(tot_fees, 2),
        "total_notional": round(tot_notional, 2),
        "orders": rows[:50],
    }
