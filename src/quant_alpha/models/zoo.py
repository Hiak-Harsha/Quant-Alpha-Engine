"""Diverse model zoo: Linear baseline, LightGBM, XGBoost, Random Forest, Neural MLP, and Classical Quant."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from xgboost import XGBClassifier, XGBRegressor

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "linear_ridge": "ElasticNet / Logistic Baseline",
    "lightgbm": "LightGBM (Leaf-wise GBDT)",
    "xgboost": "XGBoost (Depth-wise GBDT)",
    "hist_gbdt": "HistGBDT (Regularized Binned)",
    "extra_trees": "ExtraTrees Ensemble",
    "neural_mlp": "Regularized Neural MLP",
    "classical_quant": "Classical Multi-Signal Quant",
    "cs_alpha": "Cross-Sectional & HFT Flow Alpha",
    "lgbm_rank_alpha": "LightGBM Robust Huber Alpha",
}


class ClassicalSignalRegressor(BaseEstimator, RegressorMixin):
    """Interpretable rule-based quantitative signal model combining trend, MR, momentum, macro & regime."""

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "ClassicalSignalRegressor":
        self.feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        return self

    def _compute_raw_score(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            return np.zeros(len(X), dtype=float)
        trend = X.get("sig_classical_trend", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy()
        mom = X.get("sig_classical_momentum", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy()
        mr = X.get("sig_classical_mean_rev", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy()
        macro = X.get("sig_macro_risk_on", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy()
        bull_p = X.get("prob_regime_bull", pd.Series(0.33, index=X.index)).fillna(0.33).to_numpy()
        crisis_p = X.get("prob_regime_crisis", pd.Series(0.33, index=X.index)).fillna(0.33).to_numpy()

        # Blend trend + momentum + mean reversion, modulated by macro risk-on & crisis probability
        regime_mult = np.clip(1.0 + 0.35 * bull_p - 0.55 * crisis_p, 0.35, 1.35)
        raw = (0.35 * trend + 0.30 * mom + 0.15 * mr + 0.20 * macro) * regime_mult
        return np.clip(raw, -1.5, 1.5)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # Express score in approximate volatility-normalized return units
        return self._compute_raw_score(X) * 0.35


class ClassicalSignalClassifier(BaseEstimator, ClassifierMixin):
    """Probability mapping for the classical quantitative signal baseline."""

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "ClassicalSignalClassifier":
        self._reg = ClassicalSignalRegressor().fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        score = self._reg._compute_raw_score(X)
        prob_up = 1.0 / (1.0 + np.exp(-1.5 * score))
        prob_up = np.clip(prob_up, 0.05, 0.95)
        return np.column_stack([1.0 - prob_up, prob_up])


def _clip_scaled(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, -8.0, 8.0)


def _make_winsorized_scaler_pipeline(estimator: Any) -> Pipeline:
    """Create leak-free preprocessing pipeline with median imputation, robust scaling, and clipping."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", RobustScaler(quantile_range=(5.0, 95.0))),
            ("clipper", FunctionTransformer(_clip_scaled, validate=False)),
            ("model", estimator),
        ]
    )


def build_model_pair(
    model_name: str,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> Tuple[Any, Any]:
    """Return (regressor, classifier) pair for the specified model family."""
    p = dict(params or {})

    if model_name == "linear_ridge":
        alpha = float(p.get("alpha", 0.08))
        c_val = float(p.get("C", 0.12))
        clf_alpha = float(p.get("clf_alpha", 1.0 / max(c_val, 1e-6)))
        reg = _make_winsorized_scaler_pipeline(
            ElasticNet(alpha=alpha, l1_ratio=0.35, max_iter=1000, random_state=random_state)
        )
        clf = _make_winsorized_scaler_pipeline(
            LogisticRegression(alpha=clf_alpha, max_iter=500, random_state=random_state)
        )
        return reg, clf

    if model_name == "lightgbm":
        return (
            LGBMRegressor(
                n_estimators=int(p.get("n_estimators", 220)),
                learning_rate=float(p.get("learning_rate", 0.03)),
                num_leaves=int(p.get("num_leaves", 20)),
                max_depth=int(p.get("max_depth", 5)),
                min_child_samples=int(p.get("min_child_samples", 40)),
                subsample=float(p.get("subsample", 0.8)),
                subsample_freq=1,
                colsample_bytree=float(p.get("colsample_bytree", 0.7)),
                reg_alpha=float(p.get("reg_alpha", 1.0)),
                reg_lambda=float(p.get("reg_lambda", 5.0)),
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            LGBMClassifier(
                n_estimators=int(p.get("n_estimators", 220)),
                learning_rate=float(p.get("learning_rate", 0.03)),
                num_leaves=int(p.get("num_leaves", 20)),
                max_depth=int(p.get("max_depth", 5)),
                min_child_samples=int(p.get("min_child_samples", 40)),
                subsample=float(p.get("subsample", 0.8)),
                subsample_freq=1,
                colsample_bytree=float(p.get("colsample_bytree", 0.7)),
                reg_alpha=float(p.get("reg_alpha", 1.0)),
                reg_lambda=float(p.get("reg_lambda", 5.0)),
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
        )

    if model_name == "xgboost":
        xgb_params = {
            "n_estimators": int(p.get("n_estimators", 220)),
            "learning_rate": float(p.get("learning_rate", 0.025)),
            "max_depth": int(p.get("max_depth", 4)),
            "min_child_weight": float(p.get("min_child_weight", 30.0)),
            "subsample": float(p.get("subsample", 0.75)),
            "colsample_bytree": float(p.get("colsample_bytree", 0.65)),
            "reg_alpha": float(p.get("reg_alpha", 1.5)),
            "reg_lambda": float(p.get("reg_lambda", 8.0)),
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": 0,
        }
        return (
            XGBRegressor(**xgb_params, objective="reg:squarederror"),
            XGBClassifier(**xgb_params, eval_metric="logloss"),
        )

    if model_name == "hist_gbdt":
        hgb_params = {
            "max_iter": int(p.get("n_estimators", 220)),
            "learning_rate": float(p.get("learning_rate", 0.03)),
            "max_leaf_nodes": int(p.get("num_leaves", 23)),
            "max_depth": int(p.get("max_depth", 5)),
            "min_samples_leaf": int(p.get("min_samples_leaf", 50)),
            "l2_regularization": float(p.get("reg_lambda", 10.0)),
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 15,
            "random_state": random_state,
        }
        return (
            HistGradientBoostingRegressor(**hgb_params),
            HistGradientBoostingClassifier(**hgb_params),
        )

    if model_name == "extra_trees":
        et_params = {
            "n_estimators": int(p.get("n_estimators", 120)),
            "max_depth": int(p.get("max_depth", 7)),
            "min_samples_leaf": int(p.get("min_samples_leaf", 30)),
            "max_features": float(p.get("max_features", 0.5)),
            "bootstrap": True,
            "max_samples": 0.6,
            "random_state": random_state,
            "n_jobs": -1,
        }
        reg = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", ExtraTreesRegressor(**et_params))])
        clf = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", ExtraTreesClassifier(**et_params))])
        return reg, clf

    if model_name == "neural_mlp":
        hidden = p.get("hidden_layer_sizes", (48, 24))
        alpha = float(p.get("alpha", 1.5))
        reg = _make_winsorized_scaler_pipeline(
            MLPRegressor(
                hidden_layer_sizes=hidden,
                alpha=alpha,
                batch_size=512,
                learning_rate_init=0.001,
                max_iter=200,
                tol=1e-3,
                early_stopping=True,
                n_iter_no_change=6,
                random_state=random_state,
            )
        )
        clf = _make_winsorized_scaler_pipeline(
            MLPClassifier(
                hidden_layer_sizes=hidden,
                alpha=alpha,
                batch_size=512,
                learning_rate_init=0.001,
                max_iter=200,
                tol=1e-3,
                early_stopping=True,
                n_iter_no_change=6,
                random_state=random_state,
            )
        )
        return reg, clf

    if model_name == "classical_quant":
        return ClassicalSignalRegressor(), ClassicalSignalClassifier()

    if model_name == "cs_alpha":
        return CrossSectionalFactorRegressor(), CrossSectionalFactorClassifier()

    if model_name == "lgbm_rank_alpha":
        return (
            LGBMRegressor(
                objective="huber",
                alpha=float(p.get("huber_alpha", 1.35)),
                n_estimators=int(p.get("n_estimators", 260)),
                learning_rate=float(p.get("learning_rate", 0.025)),
                num_leaves=int(p.get("num_leaves", 15)),
                min_child_samples=int(p.get("min_child_samples", 80)),
                subsample=float(p.get("subsample", 0.75)),
                subsample_freq=1,
                colsample_bytree=float(p.get("colsample_bytree", 0.65)),
                reg_alpha=float(p.get("reg_alpha", 1.5)),
                reg_lambda=float(p.get("reg_lambda", 8.0)),
                n_jobs=-1,
                verbose=-1,
                random_state=random_state,
            ),
            LGBMClassifier(
                n_estimators=int(p.get("n_estimators", 260)),
                learning_rate=float(p.get("learning_rate", 0.025)),
                num_leaves=int(p.get("num_leaves", 15)),
                min_child_samples=int(p.get("min_child_samples", 80)),
                subsample=float(p.get("subsample", 0.75)),
                subsample_freq=1,
                colsample_bytree=float(p.get("colsample_bytree", 0.65)),
                reg_alpha=float(p.get("reg_alpha", 1.5)),
                reg_lambda=float(p.get("reg_lambda", 8.0)),
                n_jobs=-1,
                verbose=-1,
                random_state=random_state,
            ),
        )

    raise ValueError(f"Unknown model_name: {model_name}")


class CrossSectionalFactorRegressor(BaseEstimator, RegressorMixin):
    """Institutional cross-sectional factor model: Residual Momentum + Reversal + Low-Vol + Regime."""

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "CrossSectionalFactorRegressor":
        self.feature_names_ = list(X.columns) if isinstance(X, pd.DataFrame) else []
        return self

    def _compute_factor_score(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            return np.zeros(len(X), dtype=float)
        idio = (X.get("cs_rank_idio21", pd.Series(0.5, index=X.index)).fillna(0.5).to_numpy() - 0.5) * 2.0
        mom21 = (X.get("cs_rank_ret21", pd.Series(0.5, index=X.index)).fillna(0.5).to_numpy() - 0.5) * 2.0
        rev1 = (0.5 - X.get("cs_rank_ret1", pd.Series(0.5, index=X.index)).fillna(0.5).to_numpy()) * 2.0
        low_vol = (0.5 - X.get("cs_rank_rv21", pd.Series(0.5, index=X.index)).fillna(0.5).to_numpy()) * 2.0
        ofi_flow = np.clip(X.get("ofi_clv_vol_5", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy(), -1.0, 1.0)
        vwap_mr = -np.clip(X.get("vwap_dev_20", pd.Series(0.0, index=X.index)).fillna(0.0).to_numpy() * 10.0, -1.0, 1.0)
        bull_p = X.get("prob_regime_bull", pd.Series(0.33, index=X.index)).fillna(0.33).to_numpy()
        crisis_p = X.get("prob_regime_crisis", pd.Series(0.33, index=X.index)).fillna(0.33).to_numpy()

        regime_mult = np.clip(1.0 + 0.25 * bull_p - 0.50 * crisis_p, 0.40, 1.25)
        raw = (0.30 * idio + 0.22 * mom21 + 0.16 * rev1 + 0.16 * low_vol + 0.10 * ofi_flow + 0.06 * vwap_mr) * regime_mult
        return np.clip(raw, -1.5, 1.5)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._compute_factor_score(X) * 0.30


class CrossSectionalFactorClassifier(BaseEstimator, ClassifierMixin):
    """Isotonic-calibrated probability classifier for Cross-Sectional Factor Alpha."""

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "CrossSectionalFactorClassifier":
        self._reg = CrossSectionalFactorRegressor().fit(X, y)
        self.classes_ = np.array([0, 1])
        self._iso: Optional[IsotonicRegression] = None
        if y is not None and len(y) >= 100 and len(np.unique(y)) > 1:
            scores = self._reg._compute_factor_score(X)
            if np.std(scores) > 1e-8:
                self._iso = IsotonicRegression(y_min=0.05, y_max=0.95, out_of_bounds="clip").fit(scores, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self._reg._compute_factor_score(X)
        if self._iso is not None:
            prob_up = np.clip(self._iso.predict(scores), 0.05, 0.95)
        else:
            prob_up = np.clip(1.0 / (1.0 + np.exp(-1.2 * scores)), 0.05, 0.95)
        return np.column_stack([1.0 - prob_up, prob_up])
