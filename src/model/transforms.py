"""Fungsi imputasi, cek nilai tak hingga, dan transformasi fitur numerik."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

def build_numeric_imputer(impute_strategy: str) -> Any:
    if impute_strategy == "knn":
        return KNNImputer(n_neighbors=5)
    if impute_strategy in ("median", "mean", "most_frequent"):
        return SimpleImputer(strategy=impute_strategy)
    return SimpleImputer(strategy="median")

def validate_no_infinite(X_num: np.ndarray, context: str = "fitur numerik") -> None:
    if np.any(np.isinf(X_num)):
        raise ValueError(
            f"Data {context} mengandung nilai tak hingga. "
            "Periksa kembali kolom numerik pada file CSV Anda."
        )

def validate_numeric_transform(X_num: np.ndarray, transform_method: str) -> None:
    finite = X_num[~np.isnan(X_num)]
    if transform_method == "box-cox":
        if np.any(finite <= 0):
            raise ValueError(
                "Transformasi Box-Cox memerlukan seluruh nilai fitur numerik > 0. "
                "Pilih Yeo-Johnson untuk data yang mengandung nilai 0 atau negatif."
            )
        if X_num.ndim == 2:
            for col_idx in range(X_num.shape[1]):
                col_vals = X_num[:, col_idx]
                finite_col = col_vals[~np.isnan(col_vals)]
                if len(finite_col) > 0 and float(np.max(finite_col) - np.min(finite_col)) == 0.0:
                    raise ValueError(
                        "Transformasi Box-Cox tidak dapat diterapkan pada fitur numerik yang nilainya "
                        "konstan seluruhnya. Pilih Yeo-Johnson atau keluarkan fitur konstan tersebut."
                    )
    if transform_method == "log1p" and np.any(finite < 0):
        raise ValueError(
            "Transformasi Log (log1p) memerlukan seluruh nilai fitur numerik >= 0. "
            "Pilih Yeo-Johnson untuk data bernilai negatif."
        )

def build_numeric_transformer(transform_method: str) -> Any | None:
    if transform_method == "box-cox":
        return PowerTransformer(method="box-cox", standardize=False)
    if transform_method == "yeo-johnson":
        return PowerTransformer(method="yeo-johnson", standardize=False)
    if transform_method == "log1p":
        return FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")
    return None
