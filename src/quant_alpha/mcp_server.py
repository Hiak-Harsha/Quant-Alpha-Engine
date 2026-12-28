"""Minimal zero-dependency stdio JSON-RPC 2.0 MCP server for Quant Alpha Engine."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List

import pandas as pd

from quant_alpha.config import ARTIFACTS_DIR, HORIZON_CONFIGS, UNIVERSES
from quant_alpha.data.pit_store import PointInTimeStore
from quant_alpha.features.auto_discover import list_discovered_factors
from quant_alpha.models.autotrain import AUTOTRAIN_SCHEDULER, get_autotrain_history

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "get_passgate_status",
        "description": "Return PassGate statistical edge status and top strategy metrics across all 4 horizons.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_model_leaderboard",
        "description": "Return the saved out-of-sample walk-forward leaderboard for a given horizon.",
        "inputSchema": {
            "type": "object",
            "properties": {"horizon": {"type": "string", "enum": list(HORIZON_CONFIGS.keys())}},
            "required": ["horizon"],
        },
    },
    {
        "name": "list_universes",
        "description": "List all configured asset universes (including sector-specialized sub-universes) and ticker counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_autotrain_status",
        "description": "Return Champion-Challenger auto-retrain scheduler status and recent promotion events.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_discovered_factors",
        "description": "Return recently evaluated (accepted and rejected) automated causal factors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "horizon": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
        },
    },
    {
        "name": "get_pit_store_status",
        "description": "Return Point-in-Time multi-source SQLite store statistics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_tool_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch an MCP tool call and return a JSON-serializable payload."""
    if name == "get_passgate_status":
        out = {}
        for h in HORIZON_CONFIGS:
            lb_path = ARTIFACTS_DIR / h / "leaderboard.parquet"
            if not lb_path.exists():
                out[h] = {"available": False}
                continue
            df = pd.read_parquet(lb_path)
            ens = df[df["strategy"] == "Meta-Ensemble (Blended)"]
            row = ens.iloc[0].to_dict() if not ens.empty else df.iloc[0].to_dict()
            out[h] = {
                "available": True,
                "gate_passed": bool(row.get("gate_passed", False)),
                "edge_verdict": str(row.get("edge_verdict", "")),
                "spearman_ic": float(row.get("spearman_ic") or 0.0),
                "hit_rate_pct": float(row.get("hit_rate_pct") or 0.0),
                "sharpe": float(row.get("sharpe") or 0.0),
                "alpha_ann_pct": float(row.get("alpha_ann_pct") or 0.0),
                "hac_t_stat": float(row.get("hac_t_stat") or 0.0),
                "dsr_prob": float(row.get("dsr_prob") or 0.0),
            }
        return {"horizons": out}

    if name == "get_model_leaderboard":
        horizon = str(arguments.get("horizon", "next_day"))
        lb_path = ARTIFACTS_DIR / horizon / "leaderboard.parquet"
        if not lb_path.exists():
            return {"horizon": horizon, "rows": []}
        df = pd.read_parquet(lb_path)
        return {"horizon": horizon, "rows": df.where(pd.notna(df), None).to_dict(orient="records")}

    if name == "list_universes":
        return {"universes": {k: {"count": len(v), "sample": v[:8]} for k, v in UNIVERSES.items()}}

    if name == "get_autotrain_status":
        return {"scheduler": AUTOTRAIN_SCHEDULER.status(), "events": get_autotrain_history(limit=20)}

    if name == "get_discovered_factors":
        return {
            "factors": list_discovered_factors(
                horizon=arguments.get("horizon"),
                limit=int(arguments.get("limit", 25)),
            )
        }

    if name == "get_pit_store_status":
        return PointInTimeStore().get_status()

    raise ValueError(f"Unknown tool: {name}")


def serve_stdio() -> None:
    """Run MCP server over stdin/stdout using newline-delimited JSON-RPC 2.0."""
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = json.loads(raw)
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "quant-alpha-engine", "version": "1.0.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                payload = handle_tool_call(params.get("name", ""), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(payload, default=str)}]}
            else:
                result = {}
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        if req_id is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
