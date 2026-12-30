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


def build_temporal_patch_features(
    values: np.ndarray,
    patch_sizes: Tuple[int, ...] = (5, 10, 21),
) -> np.ndarray:
    """Aggregate a 2D (T, F) causal series into rolling mean/slope patch tokens."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_rows, n_feats = arr.shape
    blocks = [arr]
    for p in patch_sizes:
        if p <= 1 or p > max(n_rows, 2):
            blocks.append(np.zeros((n_rows, n_feats), dtype=float))
            continue
        csum = np.cumsum(np.nan_to_num(arr, nan=0.0), axis=0)
        mean_block = np.zeros_like(arr, dtype=float)
        mean_block[:p] = csum[:p] / np.arange(1, p + 1)[:, None]
        mean_block[p:] = (csum[p:] - csum[:-p]) / float(p)
        blocks.append(mean_block)
    return np.hstack(blocks)


class PatchTemporalRegressor:
    """Channel-independent patched feature projection with strong L2 regularization."""

    def __init__(self, alpha: float = 50.0, patch_sizes: Tuple[int, ...] = (5, 10, 21)) -> None:
        self.alpha = float(alpha)
        self.patch_sizes = patch_sizes
        self._scaler = RobustScaler()
        self._model = Ridge(alpha=self.alpha)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "PatchTemporalRegressor":
        X_patch = build_temporal_patch_features(np.nan_to_num(X, nan=0.0), self.patch_sizes)
        X_scaled = np.clip(self._scaler.fit_transform(X_patch), -6.0, 6.0)
        y_arr = np.nan_to_num(np.asarray(y, dtype=float), nan=0.0)
        self._model.fit(X_scaled, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_patch = build_temporal_patch_features(np.nan_to_num(X, nan=0.0), self.patch_sizes)
        X_scaled = np.clip(self._scaler.transform(X_patch), -6.0, 6.0)
        return np.asarray(self._model.predict(X_scaled), dtype=float)
