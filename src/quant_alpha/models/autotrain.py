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

    c_dsr = float(champion_metrics.get("dsr_prob", 0.0))
    n_dsr = float(challenger_metrics.get("dsr_prob", 0.0))
    c_hr = float(champion_metrics.get("hit_rate_pct", 0.0))
    n_hr = float(challenger_metrics.get("hit_rate_pct", 0.0))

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
    if c_dsr > 0.0 and (n_dsr - c_dsr) < -0.05:
        reasons.append(f"DSR regressed ({n_dsr:.3f} vs {c_dsr:.3f})")
    if c_hr > 0.0 and (n_hr - c_hr) < -2.0:
        reasons.append(f"Hit rate regressed ({n_hr:.2f}% vs {c_hr:.2f}%)")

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
    from quant_alpha.db import connect_sqlite

    with connect_sqlite(path) as conn:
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
    from quant_alpha.db import connect_sqlite

    with connect_sqlite(path, row_factory=sqlite3.Row) as conn:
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
    total_matured_count = 0
    try:
        ledger = PaperLedger()
        rep = ledger.get_summary(horizon_name=horizon)
        total_matured_count = int(rep.get("matured_count") or 0)
        raw_active = rep.get("active_matured_count")
        sample_count = int(raw_active if raw_active is not None else total_matured_count)
        if sample_count > 0 and rep.get("hit_rate_pct") is not None:
            live_hit = float(rep["hit_rate_pct"])
    except Exception:
        pass

    drift = compute_rolling_drift_status(live_hit, baseline_hit, sample_count)
    drift["scope_horizon"] = str(horizon)
    drift["total_matured_count"] = total_matured_count
    return {
        "horizon": horizon,
        "baseline_metrics": baseline_metrics,
        "drift": drift,
        "history_count": len(get_autotrain_history(horizon=horizon, db_path=db_path)),
    }


def _load_champion_metrics(horizon: str) -> Optional[Dict[str, float]]:
    """Read active Champion Meta-Ensemble OOS metrics from artifacts/<horizon>/leaderboard.parquet."""
    import pandas as pd

    from quant_alpha.config import ARTIFACTS_DIR

    lb_path = ARTIFACTS_DIR / horizon / "leaderboard.parquet"
    if not lb_path.exists():
        return None
    try:
        lb = pd.read_parquet(lb_path)
        ens = lb[lb["strategy"] == "Meta-Ensemble (Blended)"]
        if ens.empty:
            return None
        row = ens.iloc[0].to_dict()
        return {
            "spearman_ic": float(row.get("spearman_ic") or 0.0),
            "sharpe": float(row.get("sharpe") or 0.0),
            "alpha_ann_pct": float(row.get("alpha_ann_pct") or 0.0),
            "max_drawdown_pct": float(row.get("max_drawdown_pct") or 0.0),
            "hit_rate_pct": float(row.get("hit_rate_pct") or 0.0),
            "hac_t_stat": float(row.get("hac_t_stat") or 0.0),
            "dsr_prob": float(row.get("dsr_prob") or 0.0),
        }
    except Exception:
        return None


def _persist_backtest_outputs(horizon: str, bt: Any) -> None:
    """Save leaderboard, equity curves, drawdowns, and per-asset summary alongside the promoted bundle."""
    from quant_alpha.config import ARTIFACTS_DIR

    out_dir = ARTIFACTS_DIR / horizon
    out_dir.mkdir(parents=True, exist_ok=True)
    if bt.leaderboard is not None and not bt.leaderboard.empty:
        bt.leaderboard.to_parquet(out_dir / "leaderboard.parquet", index=False)
    if bt.equity_curves is not None and not bt.equity_curves.empty:
        bt.equity_curves.to_parquet(out_dir / "equity_curves.parquet")
    if bt.drawdown_curves is not None and not bt.drawdown_curves.empty:
        bt.drawdown_curves.to_parquet(out_dir / "drawdown_curves.parquet")
    if bt.per_asset_summary is not None and not bt.per_asset_summary.empty:
        bt.per_asset_summary.to_parquet(out_dir / "per_asset_summary.parquet", index=False)


def run_champion_challenger_retrain(
    horizon: str = "next_day",
    universe: str = "india_nifty100_growth",
    tune: bool = True,
    n_trials: int = 12,
    on_promote=None,
    db_path=None,
) -> Dict[str, Any]:
    """Train a fresh multimodal Challenger, compare strictly vs. Champion OOS, and promote only if better."""
    from quant_alpha.backtest.engine import run_backtest_comparison
    from quant_alpha.config import GLOBAL_DRIVERS, HORIZON_CONFIGS, UNIVERSES, EngineSettings
    from quant_alpha.data.esg_feed import ESGStore
    from quant_alpha.data.historical_news_feed import load_historical_news_df
    from quant_alpha.data.macro_feed import load_all_macro_series
    from quant_alpha.data.market_feed import fetch_universe_ohlcv
    from quant_alpha.features.pipeline import build_universe_dataset
    from quant_alpha.models.ensemble import save_ensemble_artifacts, train_and_evaluate_walkforward

    if horizon not in HORIZON_CONFIGS:
        raise ValueError(f"Unknown horizon '{horizon}'.")

    hcfg = HORIZON_CONFIGS[horizon]
    settings = EngineSettings()
    champion_metrics = _load_champion_metrics(horizon)

    tickers = list(UNIVERSES.get(universe, UNIVERSES["india_nifty100_growth"]))
    fetch_list = list(dict.fromkeys(tickers + list(GLOBAL_DRIVERS)))
    ohlcv_map, _fetch_errors = fetch_universe_ohlcv(
        fetch_list, period=hcfg.period, interval=hcfg.interval, settings=settings
    )
    macro_df = load_all_macro_series(use_cache=True, settings=settings)
    news_history_df = load_historical_news_df()
    esg_df = ESGStore().load_dataframe(tickers)
    dataset = build_universe_dataset(
        tickers,
        ohlcv_map,
        macro_df,
        hcfg,
        news_history_df=news_history_df,
        esg_df=esg_df,
    )

    # Train Challenger in memory first (save_artifacts=False) so Champion is NEVER clobbered by a worse model
    ens_res = train_and_evaluate_walkforward(
        dataset=dataset,
        horizon_cfg=hcfg,
        tune=tune,
        n_optuna_trials=n_trials,
        save_artifacts=False,
    )
    bt = run_backtest_comparison(ens_res.oof_predictions, ens_res.model_names, hcfg, settings)
    ens_row = bt.leaderboard[bt.leaderboard["strategy"] == "Meta-Ensemble (Blended)"]
    challenger_raw = ens_row.iloc[0].to_dict() if not ens_row.empty else {}
    challenger_metrics = {
        "spearman_ic": float(challenger_raw.get("spearman_ic") or 0.0),
        "sharpe": float(challenger_raw.get("sharpe") or 0.0),
        "alpha_ann_pct": float(challenger_raw.get("alpha_ann_pct") or 0.0),
        "max_drawdown_pct": float(challenger_raw.get("max_drawdown_pct") or 0.0),
        "hit_rate_pct": float(challenger_raw.get("hit_rate_pct") or 0.0),
        "hac_t_stat": float(challenger_raw.get("hac_t_stat") or 0.0),
        "dsr_prob": float(challenger_raw.get("dsr_prob") or 0.0),
    }

    if champion_metrics is None:
        decision = {
            "promote": True,
            "verdict": "PROMOTE_INITIAL",
            "ic_delta": round(challenger_metrics["spearman_ic"], 4),
            "sharpe_delta": round(challenger_metrics["sharpe"], 3),
            "alpha_delta_pct": round(challenger_metrics["alpha_ann_pct"], 2),
            "reasons": ["No existing Champion found; promoting initial trained bundle"],
        }
    else:
        decision = evaluate_challenger_promotion(champion_metrics, challenger_metrics)

    promoted = bool(decision["promote"])
    if promoted:
        save_ensemble_artifacts(ens_res)
        _persist_backtest_outputs(horizon, bt)
        if callable(on_promote):
            on_promote(horizon)
        try:
            from quant_alpha.alerts import dispatch_alert

            dispatch_alert(
                "MODEL_PROMOTED",
                f"Champion promoted for {horizon} ({universe})",
                f"IC Δ={decision['ic_delta']:+.4f}, Sharpe Δ={decision['sharpe_delta']:+.3f}, Alpha Δ={decision['alpha_delta_pct']:+.2f}%/yr",
            )
        except Exception:
            pass

    record_autotrain_event(
        horizon=horizon,
        decision=decision,
        champion_metrics=champion_metrics or {},
        challenger_metrics=challenger_metrics,
        db_path=db_path,
    )
    return {
        "horizon": horizon,
        "universe": universe,
        "promoted": promoted,
        "decision": decision,
        "champion_metrics": champion_metrics,
        "challenger_metrics": challenger_metrics,
    }


class AutoRetrainScheduler:
    """Thread-safe background scheduler running periodic Champion-Challenger retraining cycles."""

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running_job = False
        self._horizons: List[str] = ["intraday", "next_day", "swing", "longterm"]
        self._universe: str = "india_nifty100_growth"
        self._interval_hours: float = 168.0
        self._cycles: int = 0
        self._last_error: Optional[str] = None
        self._last_result: Optional[Dict[str, Any]] = None
        self._tune: bool = True
        self._n_trials: int = 12
        self._on_promote = None

    def set_on_promote(self, callback) -> None:
        self._on_promote = callback

    def run_once_async(
        self,
        horizon: str,
        universe: str = "india_nifty100_growth",
        tune: bool = True,
        n_trials: int = 12,
    ) -> Dict[str, Any]:
        import threading

        with self._lock:
            if self._running_job:
                return {"started": False, "reason": "A retraining cycle is already running.", "status": self._status_unlocked()}
            self._running_job = True

        def _worker() -> None:
            try:
                res = run_champion_challenger_retrain(
                    horizon=horizon,
                    universe=universe,
                    tune=tune,
                    n_trials=n_trials,
                    on_promote=self._on_promote,
                )
                with self._lock:
                    self._cycles += 1
                    self._last_result = res
                    self._last_error = None
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            finally:
                with self._lock:
                    self._running_job = False

        threading.Thread(target=_worker, name=f"qa-autotrain-{horizon}", daemon=True).start()
        return {
            "started": True,
            "horizon": horizon,
            "universe": universe,
            "tune": tune,
            "n_trials": n_trials,
            "status": self.status(),
        }

    def start(
        self,
        horizons: Optional[List[str]] = None,
        universe: str = "india_nifty100_growth",
        interval_hours: float = 168.0,
        tune: bool = True,
        n_trials: int = 12,
    ) -> Dict[str, Any]:
        import threading

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._status_unlocked()
            self._horizons = list(horizons or ["intraday", "next_day", "swing", "longterm"])
            self._universe = universe
            self._interval_hours = max(1.0, float(interval_hours))
            self._tune = bool(tune)
            self._n_trials = max(3, int(n_trials))
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, name="qa-autotrain-sched", daemon=True)
            self._thread.start()
        return self.status()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        return self.status()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            # Wait first so starting the scheduler doesn't immediately spike CPU
            if self._stop_event.wait(self._interval_hours * 3600.0):
                break
            for h in list(self._horizons):
                if self._stop_event.is_set():
                    break
                try:
                    with self._lock:
                        self._running_job = True
                    res = run_champion_challenger_retrain(
                        horizon=h,
                        universe=self._universe,
                        tune=self._tune,
                        n_trials=self._n_trials,
                        on_promote=self._on_promote,
                    )
                    with self._lock:
                        self._cycles += 1
                        self._last_result = res
                        self._last_error = None
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                finally:
                    with self._lock:
                        self._running_job = False

    def _status_unlocked(self) -> Dict[str, Any]:
        sched_alive = self._thread is not None and self._thread.is_alive()
        return {
            "scheduler_running": sched_alive,
            "job_running": self._running_job,
            "horizons": list(self._horizons),
            "universe": self._universe,
            "interval_hours": self._interval_hours,
            "tune": self._tune,
            "n_trials": self._n_trials,
            "cycles": self._cycles,
            "last_error": self._last_error,
            "last_result": self._last_result,
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_unlocked()


AUTOTRAIN_SCHEDULER = AutoRetrainScheduler()
