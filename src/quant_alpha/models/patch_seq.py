"""Lightweight PatchTST-inspired temporal patch regressor (CPU-safe, strongly regularized).

Segments ordered feature rows into multi-scale local temporal patches with channel-independent
scaling and L2-shrunk Ridge projection so it can be benchmarked head-to-head against GBDTs
on the exact same PurgedWalkForwardSplit without requiring GPU/CUDA dependencies.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler


def _rolling_patch_block(arr: np.ndarray, patch_sizes: Tuple[int, ...]) -> np.ndarray:
    """Compute strictly causal rolling mean patch tokens for a single ordered time series."""
    n_rows, n_feats = arr.shape
    clean = np.nan_to_num(arr, nan=0.0)
    blocks = [clean]
    for p in patch_sizes:
        if p <= 1 or n_rows == 0:
            blocks.append(clean.copy())
            continue
        csum = np.cumsum(clean, axis=0)
        mean_block = np.zeros_like(clean, dtype=float)
        head = min(p, n_rows)
        mean_block[:head] = csum[:head] / np.arange(1, head + 1)[:, None]
        if n_rows > p:
            mean_block[p:] = (csum[p:] - csum[:-p]) / float(p)
        blocks.append(mean_block)
    return np.hstack(blocks)


def build_temporal_patch_features(
    values: np.ndarray,
    patch_sizes: Tuple[int, ...] = (5, 10, 21),
    group_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Build causal multi-scale temporal patch tokens, isolated per asset when group_ids is given."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if group_ids is None:
        return _rolling_patch_block(arr, patch_sizes)

    groups = np.asarray(group_ids)
    if len(groups) != len(arr):
        raise ValueError("group_ids length must match values row count.")
    out = np.zeros((arr.shape[0], arr.shape[1] * (1 + len(patch_sizes))), dtype=float)
    for g in np.unique(groups):
        mask = groups == g
        out[mask] = _rolling_patch_block(arr[mask], patch_sizes)
    return out


class PatchTemporalRegressor:
    """Channel-independent patched feature projection with strong L2 regularization."""

    def __init__(self, alpha: float = 50.0, patch_sizes: Tuple[int, ...] = (5, 10, 21)) -> None:
        self.alpha = float(alpha)
        self.patch_sizes = patch_sizes
        self._scaler = RobustScaler()
        self._model = Ridge(alpha=self.alpha)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        group_ids: np.ndarray | None = None,
    ) -> "PatchTemporalRegressor":
        X_patch = build_temporal_patch_features(X, self.patch_sizes, group_ids=group_ids)
        X_scaled = np.clip(self._scaler.fit_transform(X_patch), -6.0, 6.0)
        y_arr = np.nan_to_num(np.asarray(y, dtype=float), nan=0.0)
        self._model.fit(X_scaled, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray, group_ids: np.ndarray | None = None) -> np.ndarray:
        X_patch = build_temporal_patch_features(X, self.patch_sizes, group_ids=group_ids)
        X_scaled = np.clip(self._scaler.transform(X_patch), -6.0, 6.0)
        return np.asarray(self._model.predict(X_scaled), dtype=float)
