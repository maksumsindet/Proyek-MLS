"""Grafik sebaran cluster 2D, jumlah anggota cluster, dan heatmap profil."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ui.theme import CHART_COLORS, NOISE_COLOR, PALETTE, apply_chart_theme
from src.model.unsupervised.pipeline import cluster_name

def plot_cluster_scatter_2d(
    coords_2d: np.ndarray,
    labels: np.ndarray,
    axis_labels: tuple[str, str],
    centers_2d: np.ndarray | None = None,
) -> go.Figure:
    fig = go.Figure()
    color_idx = 0
    for lbl in sorted(np.unique(labels).tolist()):
        mask = labels == lbl
        if int(lbl) == -1:
            color, symbol = NOISE_COLOR, "x"
        else:
            color, symbol = CHART_COLORS[color_idx % len(CHART_COLORS)], "circle"
            color_idx += 1
        fig.add_trace(
            go.Scatter(
                x=coords_2d[mask, 0],
                y=coords_2d[mask, 1],
                mode="markers",
                name=f"{cluster_name(lbl)} (n={int(np.sum(mask))})",
                marker=dict(color=color, size=8, opacity=0.82, symbol=symbol),
            )
        )

    if centers_2d is not None and len(centers_2d) > 0:
        fig.add_trace(
            go.Scatter(
                x=centers_2d[:, 0],
                y=centers_2d[:, 1],
                mode="markers",
                name="Pusat Cluster",
                marker=dict(
                    color="#FFFFFF",
                    size=13,
                    symbol="diamond",
                    line=dict(color=PALETTE["ink"], width=2),
                ),
            )
        )

    return apply_chart_theme(
        fig,
        title="Visualisasi Keanggotaan Cluster (Proyeksi 2D)",
        x_title=axis_labels[0],
        y_title=axis_labels[1],
        height=440,
    )

def plot_cluster_sizes(labels: np.ndarray) -> go.Figure:
    unique_lbls = sorted(np.unique(labels).tolist(), key=lambda x: (int(x) == -1, int(x)))
    names = [cluster_name(lbl) for lbl in unique_lbls]
    values = [int(np.sum(labels == lbl)) for lbl in unique_lbls]
    colors = [
        NOISE_COLOR if name == "Noise (-1)" else CHART_COLORS[i % len(CHART_COLORS)]
        for i, name in enumerate(names)
    ]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker_color=colors,
            text=values,
            textposition="outside",
        )
    )
    return apply_chart_theme(
        fig,
        title="Distribusi Jumlah Observasi Tiap Cluster",
        x_title="Cluster",
        y_title="Jumlah Observasi",
        height=390,
    )

def plot_cluster_profile_heatmap(profile_df: pd.DataFrame, feature_cols: list[str]) -> go.Figure:
    mat = profile_df[feature_cols].to_numpy(dtype=float)
    if len(mat) > 1:
        col_mean = np.nanmean(mat, axis=0)
        col_std = np.nanstd(mat, axis=0)
        col_std = np.where((col_std < 1e-9) | np.isnan(col_std), 1.0, col_std)
        z_mat = np.nan_to_num(np.round((mat - col_mean) / col_std, 2), nan=0.0)
    else:
        z_mat = np.zeros_like(mat)

    fig = px.imshow(
        z_mat,
        x=feature_cols,
        y=profile_df.iloc[:, 0].tolist(),
        text_auto=True,
        color_continuous_scale=[[0.0, "#D4A017"], [0.5, "#F4F8FD"], [1.0, "#002D72"]],
        zmin=-2.0,
        zmax=2.0,
        aspect="auto",
    )
    return apply_chart_theme(
        fig,
        title="Profil Rata-Rata Fitur Tiap Cluster (Skor Relatif Z-Score)",
        x_title="Variabel Fitur",
        y_title="Cluster",
        height=380,
    )
