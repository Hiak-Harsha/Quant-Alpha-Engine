"""Safe rule-based Fundamentals + ML Stock Screener (zero eval, whitelisted operators)."""

from __future__ import annotations

import operator
from typing import Any, Callable, Dict, List, Optional

from quant_alpha.data.fundamentals_feed import FundamentalsStore, compute_edge_scorecard

_OPS: Dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}

SCREENER_PRESETS: Dict[str, List[Dict[str, Any]]] = {
    "quality_compounders": [
        {"field": "roe_pct", "op": ">=", "value": 15.0},
        {"field": "debt_to_equity", "op": "<=", "value": 80.0},
        {"field": "profit_margin_pct", "op": ">=", "value": 10.0},
    ],
    "value_plus_quality": [
        {"field": "pe_trailing", "op": ">", "value": 0.0},
        {"field": "pe_trailing", "op": "<=", "value": 25.0},
        {"field": "roe_pct", "op": ">=", "value": 12.0},
    ],
    "low_leverage_growth": [
        {"field": "revenue_growth_pct", "op": ">=", "value": 10.0},
        {"field": "debt_to_equity", "op": "<=", "value": 60.0},
    ],
    "low_vol_stability": [
        {"field": "beta", "op": "<=", "value": 1.05},
        {"field": "dividend_yield_pct", "op": ">=", "value": 0.5},
    ],
}


def apply_screener_rules(
    records: List[Dict[str, Any]],
    rules: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter fundamental records safely against whitelisted numeric comparison rules."""
    out: List[Dict[str, Any]] = []
    for rec in records:
        matched = True
        for rule in rules:
            field = str(rule.get("field") or "")
            op_sym = str(rule.get("op") or ">=")
            fn = _OPS.get(op_sym)
            if fn is None or not field:
                continue
            target_val = rule.get("value")
            actual_val = rec.get(field)
            if actual_val is None or target_val is None:
                matched = False
                break
            try:
                if not fn(float(actual_val), float(target_val)):
                    matched = False
                    break
            except (TypeError, ValueError):
                matched = False
                break
        if matched:
            item = dict(rec)
            item["edge_scorecard"] = compute_edge_scorecard(item)
            out.append(item)
    out.sort(key=lambda r: int(r["edge_scorecard"]["edge_score"]), reverse=True)
    return out


def run_screener(
    preset: Optional[str] = None,
    rules: Optional[List[Dict[str, Any]]] = None,
    store: Optional[FundamentalsStore] = None,
    tickers: Optional[List[str]] = None,
) -> Dict[str, Any]:
    target_store = store or FundamentalsStore()
    records = target_store.list_all(tickers=tickers)
    active_rules = list(rules or [])
    if not active_rules and preset:
        active_rules = list(SCREENER_PRESETS.get(preset, []))
    matched = apply_screener_rules(records, active_rules)
    return {
        "preset": preset,
        "rules": active_rules,
        "available_presets": sorted(SCREENER_PRESETS.keys()),
        "total_cached": len(records),
        "matched_count": len(matched),
        "results": matched,
    }
