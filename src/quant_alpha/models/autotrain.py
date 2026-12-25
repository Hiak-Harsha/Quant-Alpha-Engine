"""Champion-Challenger auto-retraining gate, drift detector, and SQLite promotion ledger."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Dict, List, Optional


def _default_autotrain_db_path():
    from quant_alpha.config import DATA_CACHE_DIR

    return DATA_CACHE_DIR / "autotrain_history.db"


def evaluate_challenger_promotion(
    champion_metrics: Dict[str, float],
    challenger_metrics: Dict[str, float],
    min_ic_gain: float = 0.002,
    min_sharpe_gain: float = 0.05,
    max_dd_worsening_pct: float = 2.0,
) -> Dict[str, Any]:
    """Strict anti-overfitting gate deciding whether a Challenger replaces the Champion."""
    c_ic = float(champion_metrics.get("spearman_ic", 0.0))
    n_ic = float(challenger_metrics.get("spearman_ic", 0.0))
    c_sh = float(champion_metrics.get("sharpe", 0.0))
    n_sh = float(challenger_metrics.get("sharpe", 0.0))
    c_dd = float(champion_metrics.get("max_drawdown_pct", 0.0))
    n_dd = float(challenger_metrics.get("max_drawdown_pct", 0.0))
    c_al = float(champion_metrics.get("alpha_ann_pct", 0.0))
    n_al = float(challenger_metrics.get("alpha_ann_pct", 0.0))

    ic_delta = n_ic - c_ic
    sharpe_delta = n_sh - c_sh
    alpha_delta = n_al - c_al
    # Drawdowns are negative percentages; worsening means n_dd < c_dd - threshold
    dd_ok = n_dd >= (c_dd - abs(max_dd_worsening_pct))

    reasons: List[str] = []
    if ic_delta < min_ic_gain:
        reasons.append(f"IC delta {ic_delta:+.4f} < {min_ic_gain:+.4f}")
    if sharpe_delta < min_sharpe_gain:
        reasons.append(f"Sharpe delta {sharpe_delta:+.3f} < {min_sharpe_gain:+.3f}")
    if alpha_delta < 0.0:
        reasons.append(f"Alpha regressed ({alpha_delta:+.2f}%/yr)")
    if not dd_ok:
        reasons.append(f"Max DD worsened ({n_dd:.2f}% vs {c_dd:.2f}%)")

    promote = len(reasons) == 0
    return {
        "promote": promote,
        "verdict": "PROMOTE_CHALLENGER" if promote else "KEEP_CHAMPION",
        "ic_delta": round(ic_delta, 4),
        "sharpe_delta": round(sharpe_delta, 3),
        "alpha_delta_pct": round(alpha_delta, 2),
        "reasons": reasons if reasons else ["Challenger cleared all OOS promotion gates"],
    }


def compute_rolling_drift_status(
    live_hit_rate_pct: Optional[float],
    oos_baseline_hit_pct: float,
    sample_count: int,
    min_samples: int = 20,
    max_decay_pct: float = 5.0,
) -> Dict[str, Any]:
    """Detect forward accuracy decay against OOS baseline to trigger retraining."""
    if live_hit_rate_pct is None or sample_count < min_samples:
        return {
            "status": "INSUFFICIENT_LIVE_SAMPLES",
            "retrain_recommended": False,
            "sample_count": int(sample_count),
            "min_samples": int(min_samples),
            "decay_pct": 0.0,
        }
    decay = float(oos_baseline_hit_pct) - float(live_hit_rate_pct)
    retrain = decay >= abs(float(max_decay_pct))
    return {
        "status": "DRIFT_DETECTED" if retrain else "HEALTHY",
        "retrain_recommended": retrain,
        "sample_count": int(sample_count),
        "live_hit_rate_pct": round(float(live_hit_rate_pct), 2),
        "oos_baseline_hit_pct": round(float(oos_baseline_hit_pct), 2),
        "decay_pct": round(decay, 2),
    }


def record_autotrain_event(
    horizon: str,
    decision: Dict[str, Any],
    champion_metrics: Dict[str, float],
    challenger_metrics: Dict[str, float],
    db_path=None,
) -> bool:
    """Persist a Champion-Challenger evaluation decision to SQLite."""
    path = db_path or _default_autotrain_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS autotrain_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                horizon TEXT NOT NULL,
                verdict TEXT NOT NULL,
                promoted INTEGER NOT NULL,
                ic_delta REAL,
                sharpe_delta REAL,
                alpha_delta_pct REAL,
                reasons TEXT,
                champion_json TEXT,
                challenger_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO autotrain_events (
                ts, horizon, verdict, promoted, ic_delta, sharpe_delta,
                alpha_delta_pct, reasons, champion_json, challenger_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                str(horizon),
                str(decision.get("verdict", "KEEP_CHAMPION")),
                1 if decision.get("promote") else 0,
                float(decision.get("ic_delta", 0.0)),
                float(decision.get("sharpe_delta", 0.0)),
                float(decision.get("alpha_delta_pct", 0.0)),
                "; ".join(decision.get("reasons", [])),
                json.dumps(champion_metrics),
                json.dumps(challenger_metrics),
            ),
        )
    return True


def get_autotrain_history(horizon: Optional[str] = None, limit: int = 50, db_path=None) -> List[Dict[str, Any]]:
    """Return recent Champion-Challenger evaluation records."""
    path = db_path or _default_autotrain_db_path()
    if not path.exists():
        return []
    safe_limit = max(1, min(int(limit), 500))
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        if horizon:
            rows = conn.execute(
                "SELECT * FROM autotrain_events WHERE horizon = ? ORDER BY ts DESC LIMIT ?",
                (str(horizon), safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM autotrain_events ORDER BY ts DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def check_horizon_drift_and_log(horizon: str = "next_day", db_path=None) -> Dict[str, Any]:
    """Compare live paper-ledger accuracy against OOS leaderboard baseline and return status."""
    from quant_alpha.config import ARTIFACTS_DIR
    from quant_alpha.paper.ledger import PaperLedger

    baseline_hit = 50.0
    baseline_metrics: Dict[str, float] = {}
    lb_path = ARTIFACTS_DIR / horizon / "leaderboard.parquet"
    if lb_path.exists():
        try:
            import pandas as pd

            lb = pd.read_parquet(lb_path)
            ens = lb[lb["strategy"] == "Meta-Ensemble (Blended)"]
            if not ens.empty:
                row = ens.iloc[0].to_dict()
                baseline_hit = float(row.get("hit_rate_pct") or 50.0)
                baseline_metrics = {
                    "spearman_ic": float(row.get("spearman_ic") or 0.0),
                    "sharpe": float(row.get("sharpe") or 0.0),
                    "alpha_ann_pct": float(row.get("alpha_ann_pct") or 0.0),
                    "max_drawdown_pct": float(row.get("max_drawdown_pct") or 0.0),
                    "hit_rate_pct": baseline_hit,
                }
        except Exception:
            pass

    live_hit: Optional[float] = None
    sample_count = 0
    try:
        ledger = PaperLedger()
        rep = ledger.build_report()
        sample_count = int(rep.get("matured_count") or 0)
        if sample_count > 0 and rep.get("directional_accuracy_pct") is not None:
            live_hit = float(rep["directional_accuracy_pct"])
    except Exception:
        pass

    drift = compute_rolling_drift_status(live_hit, baseline_hit, sample_count)
    return {
        "horizon": horizon,
        "baseline_metrics": baseline_metrics,
        "drift": drift,
        "history_count": len(get_autotrain_history(horizon=horizon, db_path=db_path)),
    }
