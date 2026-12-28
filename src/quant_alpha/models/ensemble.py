"""Walk-forward multi-model training, dynamic regime fitting, ensemble blending, and SHAP explainability."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from quant_alpha.config import ARTIFACTS_DIR, HorizonConfig, ensure_directories
from quant_alpha.features.pipeline import PreparedDataset
from quant_alpha.features.regime import MarketRegimeDetector
from quant_alpha.models.tuner import tune_hyperparameters
from quant_alpha.models.validation import PurgedWalkForwardSplit, split_chronological_holdout
from quant_alpha.models.zoo import build_model_pair

logger = logging.getLogger(__name__)

DEFAULT_MODELS: Tuple[str, ...] = (
    "linear_ridge",
    "lightgbm",
    "xgboost",
    "hist_gbdt",
    "extra_trees",
    "neural_mlp",
    "classical_quant",
    "cs_alpha",
)


@dataclass
class MultiModelEnsembleResult:
    """Artifacts and out-of-sample walk-forward predictions from multi-model training."""

    horizon_name: str
    oof_predictions: pd.DataFrame
    feature_cols: List[str]
    model_names: List[str]
    ensemble_weights: Dict[str, float]
    tuned_params: Dict[str, Dict[str, Any]]
    final_models: Dict[str, Tuple[Any, Any]]
    final_regime_detector: MarketRegimeDetector
    ticker_to_id: Dict[str, float] = field(default_factory=dict)
    shap_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    holdout_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    regime_weights: Dict[int, Dict[str, float]] = field(default_factory=dict)


def _compute_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 20 or np.std(y_pred[mask]) < 1e-10:
        return 0.0
    corr, _ = spearmanr(y_true[mask], y_pred[mask])
    return float(corr) if np.isfinite(corr) else 0.0


def _select_causal_features(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    min_abs_ic: float = 0.005,
    min_keep: int = 24,
) -> List[str]:
    """Select features with non-trivial Spearman Rank IC strictly inside the training fold."""
    always_keep = {
        c
        for c in X_tr.columns
        if str(c).startswith(("sig_", "cs_rank_", "prob_regime_", "regime_"))
    }
    scored: List[Tuple[str, float]] = []
    for col in X_tr.columns:
        if col in always_keep:
            continue
        ic = abs(_compute_ic(y_tr, X_tr[col].to_numpy(dtype=float)))
        scored.append((str(col), ic))

    scored.sort(key=lambda item: item[1], reverse=True)
    kept = [c for c, ic in scored if ic >= min_abs_ic]
    if len(kept) < min_keep:
        kept = [c for c, _ in scored[:min_keep]]
    selected = [c for c in X_tr.columns if c in always_keep or c in set(kept)]
    return selected if selected else list(X_tr.columns)


def _learn_ensemble_weights(
    oof_df: pd.DataFrame,
    model_names: List[str],
    target_col: str = "target_vol_norm_ret",
) -> Dict[str, float]:
    """Compute non-negative out-of-fold weights emphasizing positive IC & Ridge meta-blending."""
    pred_cols = [f"pred_vol_{m}" for m in model_names]
    valid = oof_df.dropna(subset=[target_col] + pred_cols)
    if len(valid) < 50:
        w = 1.0 / len(model_names)
        return {m: w for m in model_names}

    # Combine positive-clipped IC score and non-negative Ridge meta-regression, pruning non-positive OOS IC models
    raw_ics = np.array([_compute_ic(valid[target_col].to_numpy(), valid[f"pred_vol_{m}"].to_numpy()) for m in model_names])
    pos_mask = raw_ics > 0.0
    ics = np.where(pos_mask, raw_ics, 0.0)
    try:
        meta = Ridge(alpha=50.0, positive=True, fit_intercept=False)
        meta.fit(valid[pred_cols].to_numpy(), valid[target_col].to_numpy())
        ridge_w = np.where(pos_mask, np.maximum(0.0, meta.coef_), 0.0) if pos_mask.any() else np.maximum(0.0, meta.coef_)
    except Exception:
        ridge_w = np.where(pos_mask, 1.0, 0.0) if pos_mask.any() else np.ones(len(model_names))

    if pos_mask.any():
        active_floor = pos_mask.astype(float) / float(pos_mask.sum())
        ic_norm = ics / ics.sum() if ics.sum() > 1e-6 else active_floor
        ridge_norm = ridge_w / ridge_w.sum() if ridge_w.sum() > 1e-6 else active_floor
        blended = 0.5 * ic_norm + 0.5 * ridge_norm
        blended = 0.90 * blended + 0.10 * active_floor
    else:
        ridge_norm = ridge_w / ridge_w.sum() if ridge_w.sum() > 1e-6 else np.ones(len(model_names)) / len(model_names)
        blended = 0.85 * ridge_norm + 0.15 * (1.0 / len(model_names))

    blended = blended / max(blended.sum(), 1e-12)
    return {m: round(float(w), 4) for m, w in zip(model_names, blended)}


def _learn_regime_conditional_weights(
    oof_df: pd.DataFrame,
    model_names: List[str],
    regime_col: str = "regime_state",
    target_col: str = "target_vol_norm_ret",
    min_regime_rows: int = 100,
) -> Dict[int, Dict[str, float]]:
    """Learn strictly causal, negative-IC-pruned model weights per HMM regime."""
    global_w = _learn_ensemble_weights(oof_df, model_names, target_col=target_col)
    if regime_col not in oof_df.columns:
        return {0: global_w, 1: global_w, 2: global_w}

    reg_weights: Dict[int, Dict[str, float]] = {}
    reg_vals = oof_df[regime_col].round().fillna(1).astype(int)
    for r_state in (0, 1, 2):
        sub = oof_df.loc[reg_vals == r_state]
        if len(sub) >= min_regime_rows:
            reg_weights[r_state] = _learn_ensemble_weights(sub, model_names, target_col=target_col)
        else:
            reg_weights[r_state] = dict(global_w)
    return reg_weights


def _compute_global_shap(
    lgb_regressor: Any,
    X_sample: pd.DataFrame,
) -> pd.DataFrame:
    """Compute mean |SHAP| feature importance using TreeExplainer with safe fallback."""
    if X_sample.empty:
        return pd.DataFrame()
    sample = X_sample.tail(min(600, len(X_sample))).copy()
    try:
        import shap

        explainer = shap.TreeExplainer(lgb_regressor)
        shap_vals = explainer.shap_values(sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        mean_abs = np.abs(shap_vals).mean(axis=0)
        imp = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
        return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    except Exception:
        if hasattr(lgb_regressor, "feature_importances_"):
            imp = pd.DataFrame(
                {"feature": sample.columns, "mean_abs_shap": lgb_regressor.feature_importances_}
            )
            return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return pd.DataFrame()


def train_and_evaluate_walkforward(
    dataset: PreparedDataset,
    horizon_cfg: HorizonConfig,
    model_names: Optional[List[str]] = None,
    tune: bool = True,
    n_optuna_trials: int = 12,
    random_state: int = 42,
    save_artifacts: bool = True,
    holdout_frac: float = 0.15,
) -> MultiModelEnsembleResult:
    """Run leak-free purged walk-forward training, regime detection, tuning, and untouched holdout evaluation."""
    models = list(model_names or DEFAULT_MODELS)
    panel = dataset.panel_df.copy().reset_index(drop=True)
    base_features = list(dataset.feature_cols)

    dev_idx, holdout_idx = split_chronological_holdout(
        panel["Timestamp"], holdout_frac=holdout_frac, purge_bars=horizon_cfg.purge_bars
    )
    dev_panel = panel.iloc[dev_idx].reset_index(drop=True)

    # Initial causal regime features on tuning subset only inside tuner (strictly within dev_panel)
    X_base = dev_panel[base_features].copy()
    y_vol = dev_panel[dataset.target_vol_ret_col].to_numpy(dtype=float)
    y_dir = dev_panel[dataset.target_dir_col].to_numpy(dtype=int)
    timestamps = dev_panel["Timestamp"]

    tuned_params: Dict[str, Dict[str, Any]] = {m: {} for m in models}
    if tune:
        tuned_params.update(
            tune_hyperparameters(
                X=X_base,
                y_vol_ret=y_vol,
                timestamps=timestamps,
                purge_bars=horizon_cfg.purge_bars,
                embargo_bars=horizon_cfg.embargo_bars,
                n_trials=n_optuna_trials,
                random_state=random_state,
            )
        )

    splitter = PurgedWalkForwardSplit(
        n_splits=horizon_cfg.n_splits,
        purge_bars=horizon_cfg.purge_bars,
        embargo_bars=horizon_cfg.embargo_bars,
        min_train_frac=0.42,
    )

    regime_cols = ["regime_state", "prob_regime_bull", "prob_regime_chop", "prob_regime_crisis"]

    oof_chunks: List[pd.DataFrame] = []

    for fold_id, (tr_idx, te_idx) in enumerate(splitter.split(timestamps)):
        logger.info("Walk-forward fold %d: train=%d rows, test=%d rows", fold_id + 1, len(tr_idx), len(te_idx))
        # Fit chronological market-level HMM strictly on training fold to avoid interleaving & leakage
        reg_detector = MarketRegimeDetector(random_state=random_state).fit(
            X_base.iloc[tr_idx], timestamps=timestamps.iloc[tr_idx]
        )
        tr_regime = reg_detector.predict_proba(X_base.iloc[tr_idx], timestamps=timestamps.iloc[tr_idx])
        te_regime = reg_detector.predict_proba(X_base.iloc[te_idx], timestamps=timestamps.iloc[te_idx])

        X_tr = pd.concat([X_base.iloc[tr_idx].reset_index(drop=True), tr_regime.reset_index(drop=True)], axis=1)
        X_te = pd.concat([X_base.iloc[te_idx].reset_index(drop=True), te_regime.reset_index(drop=True)], axis=1)
        fold_cols = _select_causal_features(X_tr, y_vol[tr_idx])
        X_tr_sel = X_tr[fold_cols]
        X_te_sel = X_te[fold_cols]

        fold_out = dev_panel.loc[
            te_idx,
            [
                "Timestamp",
                "ticker",
                "close_price",
                "bar_ret_1",
                "est_ann_vol",
                "horizon_vol",
                "target_fwd_ret",
                "target_vol_norm_ret",
                "target_up",
                "sig_classical_trend",
                "sig_classical_mean_rev",
                "sig_classical_momentum",
                "sig_macro_risk_on",
            ],
        ].copy().reset_index(drop=True)
        fold_out["fold"] = fold_id
        for rc in regime_cols:
            fold_out[rc] = te_regime[rc].to_numpy()

        for m in models:
            reg_model, clf_model = build_model_pair(m, params=tuned_params.get(m), random_state=random_state)
            reg_model.fit(X_tr_sel, y_vol[tr_idx])
            clf_model.fit(X_tr_sel, y_dir[tr_idx])

            pred_vol = np.clip(reg_model.predict(X_te_sel), -3.0, 3.0)
            prob_up = clf_model.predict_proba(X_te_sel)[:, 1]
            pred_ret = pred_vol * fold_out["horizon_vol"].to_numpy()

            fold_out[f"pred_vol_{m}"] = pred_vol
            fold_out[f"pred_ret_{m}"] = pred_ret
            fold_out[f"prob_up_{m}"] = prob_up

        oof_chunks.append(fold_out)

    if not oof_chunks:
        raise ValueError("Purged walk-forward split yielded zero valid evaluation folds.")

    oof_df = pd.concat(oof_chunks, ignore_index=True).sort_values(["Timestamp", "ticker"]).reset_index(drop=True)

    # Strictly causal fold-by-fold ensemble weighting: fold k uses weights learned ONLY on folds < k
    oof_df["pred_vol_ensemble"] = np.nan
    oof_df["prob_up_ensemble"] = np.nan
    equal_w = {m: 1.0 / len(models) for m in models}
    unique_folds = sorted(oof_df["fold"].unique())

    for fid in unique_folds:
        fold_mask = oof_df["fold"] == fid
        prior_mask = oof_df["fold"] < fid
        if prior_mask.sum() >= 50:
            fold_w = _learn_ensemble_weights(oof_df.loc[prior_mask], models, target_col="target_vol_norm_ret")
            fold_reg_w = _learn_regime_conditional_weights(
                oof_df.loc[prior_mask], models, regime_col="regime_state", target_col="target_vol_norm_ret"
            )
        else:
            fold_w = equal_w
            fold_reg_w = {0: equal_w, 1: equal_w, 2: equal_w}

        vol_mat_f = np.column_stack([oof_df.loc[fold_mask, f"pred_vol_{m}"].to_numpy() for m in models])
        prob_mat_f = np.column_stack([oof_df.loc[fold_mask, f"prob_up_{m}"].to_numpy() for m in models])
        if "regime_state" in oof_df.columns and prior_mask.sum() >= 150:
            r_arr = oof_df.loc[fold_mask, "regime_state"].round().fillna(1).astype(int).to_numpy()
            w_mat = np.vstack([[fold_reg_w.get(int(rv), fold_w)[m] for m in models] for rv in r_arr])
            oof_df.loc[fold_mask, "pred_vol_ensemble"] = np.sum(vol_mat_f * w_mat, axis=1)
            oof_df.loc[fold_mask, "prob_up_ensemble"] = np.sum(prob_mat_f * w_mat, axis=1)
        else:
            w_vec_f = np.array([fold_w[m] for m in models])
            oof_df.loc[fold_mask, "pred_vol_ensemble"] = vol_mat_f @ w_vec_f
            oof_df.loc[fold_mask, "prob_up_ensemble"] = prob_mat_f @ w_vec_f

    # Production ensemble weights (global + per-regime) learned across all OOF history
    weights = _learn_ensemble_weights(oof_df, models, target_col="target_vol_norm_ret")
    regime_weights = _learn_regime_conditional_weights(
        oof_df, models, regime_col="regime_state", target_col="target_vol_norm_ret"
    )
    logger.info("Learned regime-conditional weights for %d regimes.", len(regime_weights))

    vol_preds_mat = np.column_stack([oof_df[f"pred_vol_{m}"].to_numpy() for m in models])
    oof_df["pred_ret_ensemble"] = oof_df["pred_vol_ensemble"] * oof_df["horizon_vol"]
    oof_df["model_disagreement_std"] = np.std(vol_preds_mat, axis=1)
    ens_sign = np.sign(oof_df["pred_vol_ensemble"].to_numpy())[:, None]
    oof_df["model_agreement_pct"] = (np.sign(vol_preds_mat) == ens_sign).mean(axis=1) * 100.0

    # Evaluate once on untouched final holdout (using models fit strictly on dev_panel)
    holdout_df = pd.DataFrame()
    if len(holdout_idx) > 0:
        holdout_panel = panel.iloc[holdout_idx].reset_index(drop=True)
        dev_regime = MarketRegimeDetector(random_state=random_state).fit(X_base, timestamps=timestamps)
        dev_reg_feats = dev_regime.predict_proba(X_base, timestamps=timestamps)
        ho_X_base = holdout_panel[base_features].copy()
        ho_reg_feats = dev_regime.predict_proba(ho_X_base, timestamps=holdout_panel["Timestamp"])

        X_dev_full = pd.concat([X_base.reset_index(drop=True), dev_reg_feats.reset_index(drop=True)], axis=1)
        X_ho_full = pd.concat([ho_X_base.reset_index(drop=True), ho_reg_feats.reset_index(drop=True)], axis=1)
        dev_sel_cols = _select_causal_features(X_dev_full, y_vol)
        X_dev_sel = X_dev_full[dev_sel_cols]
        X_ho_sel = X_ho_full[dev_sel_cols]

        holdout_df = holdout_panel[
            [
                "Timestamp",
                "ticker",
                "close_price",
                "bar_ret_1",
                "est_ann_vol",
                "horizon_vol",
                "target_fwd_ret",
                "target_vol_norm_ret",
                "target_up",
            ]
        ].copy().reset_index(drop=True)
        for rc in regime_cols:
            holdout_df[rc] = ho_reg_feats[rc].to_numpy()

        for m in models:
            reg_m, clf_m = build_model_pair(m, params=tuned_params.get(m), random_state=random_state)
            reg_m.fit(X_dev_sel, y_vol)
            clf_m.fit(X_dev_sel, y_dir)
            pv = np.clip(reg_m.predict(X_ho_sel), -3.0, 3.0)
            pu = clf_m.predict_proba(X_ho_sel)[:, 1]
            holdout_df[f"pred_vol_{m}"] = pv
            holdout_df[f"pred_ret_{m}"] = pv * holdout_df["horizon_vol"].to_numpy()
            holdout_df[f"prob_up_{m}"] = pu

        ho_vol_mat = np.column_stack([holdout_df[f"pred_vol_{m}"].to_numpy() for m in models])
        ho_prob_mat = np.column_stack([holdout_df[f"prob_up_{m}"].to_numpy() for m in models])
        if "regime_state" in holdout_df.columns and regime_weights:
            ho_reg = holdout_df["regime_state"].round().fillna(1).astype(int).to_numpy()
            ho_w_mat = np.vstack([[regime_weights.get(int(rv), weights)[m] for m in models] for rv in ho_reg])
            holdout_df["pred_vol_ensemble"] = np.sum(ho_vol_mat * ho_w_mat, axis=1)
            holdout_df["prob_up_ensemble"] = np.sum(ho_prob_mat * ho_w_mat, axis=1)
        else:
            w_vec = np.array([weights[m] for m in models])
            holdout_df["pred_vol_ensemble"] = ho_vol_mat @ w_vec
            holdout_df["prob_up_ensemble"] = ho_prob_mat @ w_vec
        holdout_df["pred_ret_ensemble"] = holdout_df["pred_vol_ensemble"] * holdout_df["horizon_vol"]

    # Fit final production models on 100% of available canonical history with causal pruning
    X_all_base = panel[base_features].copy()
    y_all_vol = panel[dataset.target_vol_ret_col].to_numpy(dtype=float)
    y_all_dir = panel[dataset.target_dir_col].to_numpy(dtype=int)
    all_ts = panel["Timestamp"]

    final_regime = MarketRegimeDetector(random_state=random_state).fit(X_all_base, timestamps=all_ts)
    full_regime_df = final_regime.predict_proba(X_all_base, timestamps=all_ts)
    X_full = pd.concat([X_all_base.reset_index(drop=True), full_regime_df.reset_index(drop=True)], axis=1)
    prod_sel_cols = _select_causal_features(X_full, y_all_vol)
    X_full_sel = X_full[prod_sel_cols]

    final_models: Dict[str, Tuple[Any, Any]] = {}
    for m in models:
        reg_model, clf_model = build_model_pair(m, params=tuned_params.get(m), random_state=random_state)
        reg_model.fit(X_full_sel, y_all_vol)
        clf_model.fit(X_full_sel, y_all_dir)
        final_models[m] = (reg_model, clf_model)

    shap_df = pd.DataFrame()
    if "lightgbm" in final_models:
        shap_df = _compute_global_shap(final_models["lightgbm"][0], X_full_sel)

    result = MultiModelEnsembleResult(
        horizon_name=horizon_cfg.name,
        oof_predictions=oof_df,
        feature_cols=prod_sel_cols,
        model_names=models,
        ensemble_weights=weights,
        tuned_params=tuned_params,
        final_models=final_models,
        final_regime_detector=final_regime,
        ticker_to_id=dataset.ticker_to_id,
        shap_importance=shap_df,
        holdout_predictions=holdout_df,
        regime_weights=regime_weights,
    )

    if save_artifacts:
        save_ensemble_artifacts(result)

    return result


def save_ensemble_artifacts(result: MultiModelEnsembleResult) -> Path:
    """Persist trained models, OOF predictions, SHAP importance, and metadata to disk."""
    ensure_directories()
    out_dir = ARTIFACTS_DIR / result.horizon_name
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "horizon_name": result.horizon_name,
            "feature_cols": result.feature_cols,
            "model_names": result.model_names,
            "ensemble_weights": result.ensemble_weights,
            "regime_weights": result.regime_weights,
            "tuned_params": result.tuned_params,
            "final_models": result.final_models,
            "final_regime_detector": result.final_regime_detector,
            "ticker_to_id": result.ticker_to_id,
        },
        out_dir / "ensemble_bundle.joblib",
        compress=3,
    )
    result.oof_predictions.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    if not result.holdout_predictions.empty:
        result.holdout_predictions.to_parquet(out_dir / "holdout_predictions.parquet", index=False)
    for stale in ("leaderboard.parquet", "equity_curves.parquet", "drawdown_curves.parquet", "per_asset_summary.parquet"):
        (out_dir / stale).unlink(missing_ok=True)
    if not result.shap_importance.empty:
        result.shap_importance.to_parquet(out_dir / "shap_importance.parquet", index=False)
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "horizon_name": result.horizon_name,
                "model_names": result.model_names,
                "ensemble_weights": result.ensemble_weights,
                "regime_weights": {str(k): v for k, v in result.regime_weights.items()},
                "tuned_params": result.tuned_params,
                "n_oof_rows": int(len(result.oof_predictions)),
                "n_holdout_rows": int(len(result.holdout_predictions)),
                "n_features": int(len(result.feature_cols)),
            },
            f,
            indent=2,
        )

    try:
        from datetime import datetime, timezone

        from quant_alpha.models.registry import ModelRegistry

        version_tag = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
        ModelRegistry().register(
            model_id=f"ensemble_{result.horizon_name}",
            version=version_tag,
            horizon=result.horizon_name,
            market="MULTI",
            n_oof_rows=int(len(result.oof_predictions)),
            n_holdout_rows=int(len(result.holdout_predictions)),
            n_features=int(len(result.feature_cols)),
            metrics={"ensemble_weights": result.ensemble_weights},
            artifact_path=str(out_dir),
            status="VALIDATION",
        )
    except Exception as exc:
        logger.debug("ModelRegistry registration skipped: %s", exc)

    return out_dir


def load_ensemble_artifacts(horizon_name: str) -> Dict[str, Any]:
    """Load persisted model bundle, OOF predictions, and SHAP table for a horizon."""
    out_dir = ARTIFACTS_DIR / horizon_name
    bundle_path = out_dir / "ensemble_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"No trained model bundle found for horizon '{horizon_name}' at {bundle_path}.")
    bundle = joblib.load(bundle_path)
    oof_path = out_dir / "oof_predictions.parquet"
    shap_path = out_dir / "shap_importance.parquet"
    bundle["oof_predictions"] = pd.read_parquet(oof_path) if oof_path.exists() else pd.DataFrame()
    bundle["shap_importance"] = pd.read_parquet(shap_path) if shap_path.exists() else pd.DataFrame()
    return bundle
