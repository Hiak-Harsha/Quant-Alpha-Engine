"""Alpha Factor Discovery and Feature Evidence Registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class FactorEvidenceRecord:
    """Out-of-sample statistical evidence record for a single candidate alpha feature."""

    feature: str
    category: str
    mean_ic: float
    ic_std: float
    ic_ir: float
    positive_ic_pct: float
    turnover_proxy: float
    missing_pct: float
    status: str  # STRONG_EVIDENCE | MODERATE_EVIDENCE | WEAK_EVIDENCE | REDUNDANT | NO_INCREMENTAL_VALUE | DATA_QUALITY_FAILURE
    n_timestamps: int


def _infer_feature_category(name: str) -> str:
    if name.startswith(("ret_", "log_ret_", "mom_", "dist_sma_", "macd_", "adx_", "di_")):
        return "Momentum & Trend"
    if name.startswith(("rsi_", "bb_", "price_zscore_")):
        return "Mean Reversion & Oscillators"
    if name.startswith(("rv_", "garch_", "parkinson_", "gk_", "atr_", "vol_of_vol")):
        return "Volatility"
    if name.startswith(("vol_ratio", "vol_zscore", "amihud_", "obv_")):
        return "Liquidity & Volume"
    if name.startswith(("drv_", "corr21_", "corr63_", "beta_", "idio_", "fred_", "vix_", "yield_")):
        return "Cross-Asset & Macro"
    if name.startswith("cs_"):
        return "Cross-Sectional Rank"
    if name.startswith(("prob_regime_", "regime_")):
        return "Market Regime"
    return "Microstructure & Calendar"


def evaluate_feature_registry(
    panel_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "target_vol_norm_ret",
    min_cross_section: int = 4,
) -> List[Dict[str, object]]:
    """Evaluate every feature's cross-sectional Rank IC, stability, turnover, and evidence status."""
    if panel_df.empty or target_col not in panel_df.columns:
        return []

    records: List[FactorEvidenceRecord] = []
    valid_feats = [f for f in feature_cols if f in panel_df.columns]
    if not valid_feats:
        return []

    # Vectorized per-timestamp Spearman Rank IC (identical to per-group spearmanr, ~100x faster)
    work_cols = ["Timestamp", target_col] + valid_feats
    work = panel_df[work_cols].copy()
    ranked = work.groupby("Timestamp", sort=True)[[target_col] + valid_feats].rank(method="average")
    ranked["Timestamp"] = work["Timestamp"].values

    for feat in valid_feats:
        missing_pct = float(panel_df[feat].isna().mean() * 100.0)
        if missing_pct > 45.0:
            records.append(
                FactorEvidenceRecord(
                    feature=feat,
                    category=_infer_feature_category(feat),
                    mean_ic=0.0,
                    ic_std=0.0,
                    ic_ir=0.0,
                    positive_ic_pct=0.0,
                    turnover_proxy=0.0,
                    missing_pct=round(missing_pct, 2),
                    status="DATA_QUALITY_FAILURE",
                    n_timestamps=0,
                )
            )
            continue

        pair = ranked[["Timestamp", feat, target_col]].dropna()
        if pair.empty:
            ics: List[float] = []
        else:
            counts = pair.groupby("Timestamp", sort=False)[feat].transform("count")
            pair = pair[counts >= min_cross_section]
            if pair.empty:
                ics = []
            else:
                g = pair.groupby("Timestamp", sort=False)
                fx = pair[feat] - g[feat].transform("mean")
                fy = pair[target_col] - g[target_col].transform("mean")
                num = (fx * fy).groupby(pair["Timestamp"], sort=False).sum()
                den_x = (fx * fx).groupby(pair["Timestamp"], sort=False).sum()
                den_y = (fy * fy).groupby(pair["Timestamp"], sort=False).sum()
                denom = np.sqrt(den_x * den_y)
                corr_s = (num / denom.replace(0.0, np.nan)).dropna()
                ics = [float(v) for v in corr_s.to_numpy() if np.isfinite(v)]

        if len(ics) < 10:
            records.append(
                FactorEvidenceRecord(
                    feature=feat,
                    category=_infer_feature_category(feat),
                    mean_ic=0.0,
                    ic_std=0.0,
                    ic_ir=0.0,
                    positive_ic_pct=0.0,
                    turnover_proxy=0.0,
                    missing_pct=round(missing_pct, 2),
                    status="WEAK_EVIDENCE",
                    n_timestamps=len(ics),
                )
            )
            continue

        ic_arr = np.asarray(ics, dtype=float)
        mean_ic = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
        ic_ir = (mean_ic / ic_std) if ic_std > 1e-8 else 0.0
        sign = 1.0 if mean_ic >= 0 else -1.0
        pos_pct = float(np.mean((ic_arr * sign) > 0) * 100.0)

        # Turnover proxy: 1 - lag-1 rank autocorrelation across assets
        try:
            ac = panel_df.groupby("ticker")[feat].apply(lambda s: s.autocorr(lag=1)).dropna()
            turnover_proxy = float(np.clip(1.0 - ac.mean(), 0.0, 2.0)) if not ac.empty else 0.5
        except Exception:
            turnover_proxy = 0.5

        abs_ic = abs(mean_ic)
        abs_ir = abs(ic_ir)
        if abs_ic >= 0.03 and abs_ir >= 0.25 and pos_pct >= 55.0:
            status = "STRONG_EVIDENCE"
        elif abs_ic >= 0.015 and abs_ir >= 0.12:
            status = "MODERATE_EVIDENCE"
        elif abs_ic >= 0.005:
            status = "WEAK_EVIDENCE"
        else:
            status = "NO_INCREMENTAL_VALUE"

        records.append(
            FactorEvidenceRecord(
                feature=feat,
                category=_infer_feature_category(feat),
                mean_ic=round(mean_ic, 4),
                ic_std=round(ic_std, 4),
                ic_ir=round(ic_ir, 3),
                positive_ic_pct=round(pos_pct, 1),
                turnover_proxy=round(turnover_proxy, 3),
                missing_pct=round(missing_pct, 2),
                status=status,
                n_timestamps=len(ics),
            )
        )

    records.sort(key=lambda r: abs(r.ic_ir), reverse=True)
    return [asdict(r) for r in records]
