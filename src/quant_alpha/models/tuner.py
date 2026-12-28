"""Optuna hyperparameter tuning using strictly purged inner walk-forward CV & cross-sectional Rank IC."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import optuna
import pandas as pd
from scipy.stats import spearmanr

from quant_alpha.models.validation import PurgedWalkForwardSplit
from quant_alpha.models.zoo import build_model_pair

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


def _safe_spearman_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 20 or np.std(y_pred[mask]) < 1e-10:
        return 0.0
    corr, _ = spearmanr(y_true[mask], y_pred[mask])
    return float(corr) if np.isfinite(corr) else 0.0


def _cross_sectional_rank_ic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.Series,
    min_cross_section: int = 8,
) -> float:
    """Compute mean per-date cross-sectional Spearman Rank IC, falling back to pooled IC for narrow universes."""
    df_tmp = pd.DataFrame({"ts": timestamps.to_numpy(), "y": y_true, "p": y_pred})
    cs_ics: List[float] = []
    for _, grp in df_tmp.groupby("ts", sort=False):
        if len(grp) < min_cross_section:
            continue
        yv = grp["y"].to_numpy(dtype=float)
        pv = grp["p"].to_numpy(dtype=float)
        mask = np.isfinite(yv) & np.isfinite(pv)
        if mask.sum() >= min_cross_section and np.std(pv[mask]) > 1e-10 and np.std(yv[mask]) > 1e-10:
            c, _ = spearmanr(yv[mask], pv[mask])
            if np.isfinite(c):
                cs_ics.append(float(c))
    if len(cs_ics) >= 5:
        return float(np.mean(cs_ics))
    return _safe_spearman_ic(y_true, y_pred)


def _select_fold_features(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    min_abs_ic: float = 0.005,
    min_keep: int = 24,
) -> List[str]:
    """Causal in-fold feature pruning matching ensemble.py walk-forward CV."""
    always_keep = {
        c for c in X_tr.columns if str(c).startswith(("sig_", "cs_rank_", "prob_regime_", "regime_"))
    }
    scored = []
    for col in X_tr.columns:
        if col in always_keep:
            continue
        ic = abs(_safe_spearman_ic(y_tr, X_tr[col].to_numpy(dtype=float)))
        scored.append((str(col), ic))
    scored.sort(key=lambda item: item[1], reverse=True)
    kept = [c for c, ic in scored if ic >= min_abs_ic]
    if len(kept) < min_keep:
        kept = [c for c, _ in scored[:min_keep]]
    selected = [c for c in X_tr.columns if c in always_keep or c in set(kept)]
    return selected if selected else list(X_tr.columns)


def _tune_single_family(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    timestamps: pd.Series,
    purge_bars: int,
    embargo_bars: int,
    n_trials: int,
    random_state: int,
) -> Dict[str, Any]:
    splitter = PurgedWalkForwardSplit(
        n_splits=3,
        purge_bars=purge_bars,
        embargo_bars=embargo_bars,
        min_train_frac=0.45,
    )
    try:
        folds = list(splitter.split(timestamps))
    except ValueError:
        return {}
    if not folds:
        return {}

    # Precompute causal pruned feature set strictly inside each inner training fold (faster + matches CV)
    fold_features = [_select_fold_features(X_train.iloc[tr_idx], y_train[tr_idx]) for tr_idx, _ in folds]

    def objective(trial: optuna.Trial) -> float:
        if model_name in {"lightgbm", "lgbm_rank_alpha"}:
            params: Dict[str, Any] = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 320),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 36),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 90),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
            }
            if model_name == "lgbm_rank_alpha":
                params["huber_alpha"] = trial.suggest_float("huber_alpha", 0.8, 2.0)
        elif model_name == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 300),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 60.0),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
            }
        elif model_name == "hist_gbdt":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 260),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 12, 35),
                "max_depth": trial.suggest_int("max_depth", 3, 6),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 25, 90),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
            }
        elif model_name == "linear_ridge":
            params = {
                "alpha": trial.suggest_float("alpha", 0.005, 1.0, log=True),
                "C": trial.suggest_float("C", 0.01, 1.0, log=True),
            }
        else:
            return 0.0

        ics = []
        for (tr_idx, va_idx), fcols in zip(folds, fold_features):
            reg, _ = build_model_pair(model_name, params=params, random_state=random_state)
            reg.fit(X_train.iloc[tr_idx][fcols], y_train[tr_idx])
            preds = reg.predict(X_train.iloc[va_idx][fcols])
            ics.append(_cross_sectional_rank_ic(y_train[va_idx], preds, timestamps.iloc[va_idx]))

        mean_ic = float(np.mean(ics))
        std_ic = float(np.std(ics))
        # Reward consistent positive cross-sectional rank IC across folds rather than one lucky spike
        return mean_ic - 0.25 * std_ic

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=max(5, n_trials), show_progress_bar=False)
    return dict(study.best_params)


def tune_hyperparameters(
    X: pd.DataFrame,
    y_vol_ret: np.ndarray,
    timestamps: pd.Series,
    purge_bars: int,
    embargo_bars: int,
    n_trials: int = 12,
    random_state: int = 42,
    tune_frac: float = 0.40,
) -> Dict[str, Dict[str, Any]]:
    """Tune key model families strictly on the initial pre-CV training window to prevent test leakage."""
    ts = pd.to_datetime(timestamps).reset_index(drop=True)
    unique_ts = np.sort(ts.unique())
    # Tune strictly on the earliest `tune_frac` (default 40%) so walk-forward test folds (>=42%) remain unseen
    frac = float(np.clip(tune_frac, 0.25, 0.60))
    cutoff_idx = max(int(len(unique_ts) * frac), min(len(unique_ts) - 1, 40))
    cutoff_ts = unique_ts[cutoff_idx]
    mask = (ts <= cutoff_ts).to_numpy()

    X_sub = X.iloc[mask].reset_index(drop=True)
    y_sub = y_vol_ret[mask]
    ts_sub = ts.iloc[mask].reset_index(drop=True)

    best_params: Dict[str, Dict[str, Any]] = {}
    for family in ("linear_ridge", "lightgbm", "xgboost", "hist_gbdt", "lgbm_rank_alpha"):
        try:
            best_params[family] = _tune_single_family(
                model_name=family,
                X_train=X_sub,
                y_train=y_sub,
                timestamps=ts_sub,
                purge_bars=purge_bars,
                embargo_bars=embargo_bars,
                n_trials=n_trials,
                random_state=random_state,
            )
            logger.info("Tuned %s params: %s", family, best_params[family])
        except Exception as exc:
            logger.warning("Tuning failed for %s (%s); using defaults.", family, exc)
            best_params[family] = {}

    return best_params
