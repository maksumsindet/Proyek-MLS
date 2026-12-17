"""Scaling fitur, estimasi eps DBSCAN, dan metrik evaluasi clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def fit_scaler(X: np.ndarray, scaling_method: str) -> tuple[np.ndarray, Any | None]:
    if scaling_method == "StandardScaler":
        scaler = StandardScaler()
        return scaler.fit_transform(X), scaler
    if scaling_method == "MinMaxScaler":
        scaler = MinMaxScaler()
        return scaler.fit_transform(X), scaler
    return X.copy(), None

def scale_matrix(X: np.ndarray, scaling_method: str) -> np.ndarray:
    return fit_scaler(X, scaling_method)[0]

def kth_neighbor_distances(X: np.ndarray, k: int, metric: str = "euclidean") -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    return distances[:, -1]

def suggest_dbscan_eps(X_scaled: np.ndarray, k: int = 5) -> float:
    n = len(X_scaled)
    if n < 3:
        return 0.5
    k_eff = min(max(2, int(k)), n - 1)
    eps = float(np.percentile(kth_neighbor_distances(X_scaled, k_eff), 80))
    return round(max(eps, 0.05), 3)

def compute_internal_metrics(
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> tuple[float | None, float | None, float | None, np.ndarray | None, str]:
    non_noise = labels != -1
    X_eval = X_scaled[non_noise]
    labels_eval = labels[non_noise]
    n_unique = len(np.unique(labels_eval))

    if n_unique < 2:
        note = "Metrik validasi internal tidak dihitung karena jumlah cluster valid kurang dari 2."
        return None, None, None, None, note
    if n_unique >= len(X_eval):
        note = "Metrik validasi internal tidak dihitung karena setiap observasi membentuk cluster sendiri."
        return None, None, None, None, note

    sil = float(silhouette_score(X_eval, labels_eval))
    dbi = float(davies_bouldin_score(X_eval, labels_eval))
    chi = float(calinski_harabasz_score(X_eval, labels_eval))
    sil_samples = silhouette_samples(X_eval, labels_eval)

    note = (
        "Metrik dievaluasi pada observasi non-noise."
        if np.any(~non_noise)
        else "Metrik dievaluasi pada seluruh observasi."
    )
    return sil, dbi, chi, sil_samples, note
