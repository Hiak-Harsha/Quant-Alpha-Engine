"""Execution reconciliation, live L2 quote mark-to-market, and SL/TP trigger monitor."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from quant_alpha.data.broker_feed import fetch_groww_l2_microstructure
from quant_alpha.data.live_quotes import fetch_live_quotes
from quant_alpha.paper.simulator import PaperBrokerSimulator


def reconcile_account_execution(
    sim: PaperBrokerSimulator,
    account_id: str,
    tickers: Optional[List[str]] = None,
    use_groww_l2: bool = True,
) -> Dict[str, Any]:
    """Mark-to-market positions with Groww L2 / live quotes and trigger SL/TP/limit fills."""
    base_snap = sim.get_portfolio_snapshot(account_id)
    pos_df = base_snap.get("positions_df")
    ord_df = base_snap.get("orders_df")

    sym_set = set(tickers or [])
    if pos_df is not None and not pos_df.empty and "ticker" in pos_df.columns:
        sym_set.update(str(t) for t in pos_df["ticker"].dropna().tolist())
    if ord_df is not None and not ord_df.empty and "status" in ord_df.columns and "ticker" in ord_df.columns:
        open_ords = ord_df[ord_df["status"].isin(["OPEN", "PENDING"])]
        sym_set.update(str(t) for t in open_ords["ticker"].dropna().tolist())

    symbols = sorted(sym_set)
    price_map: Dict[str, float] = {}
    l2_quotes: Dict[str, Dict[str, Any]] = {}
    l2_hits = 0

    for sym in symbols:
        if use_groww_l2 and (sym.endswith(".NS") or sym.endswith(".BO")):
            q = fetch_groww_l2_microstructure(sym)
            if q.get("connected") and float(q.get("last_price") or 0.0) > 0:
                price_map[sym] = float(q["last_price"])
                l2_quotes[sym] = q
                l2_hits += 1

    missing = [s for s in symbols if s not in price_map]
    if missing:
        try:
            fallback = fetch_live_quotes(missing)
            for s, info in (fallback or {}).items():
                px = float(info.get("price") or 0.0) if isinstance(info, dict) else 0.0
                if px > 0:
                    price_map[s] = px
        except Exception:
            pass

    updated = sim.get_portfolio_snapshot(account_id, price_map=price_map or None)
    updated_pos = updated.get("positions_df")
    return {
        "account_id": account_id,
        "symbols_checked": len(symbols),
        "prices_updated": len(price_map),
        "l2_connected_count": l2_hits,
        "l2_quotes": l2_quotes,
        "price_map": price_map,
        "positions_count": 0 if updated_pos is None else int(len(updated_pos)),
        "equity": float(updated.get("total_equity", 0.0)),
        "cash": float(updated.get("cash", 0.0)),
        "unrealized_pnl": float(updated.get("unrealized_pnl", 0.0)),
        "realized_pnl": float(updated.get("realized_pnl", 0.0)),
    }
