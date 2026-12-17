"""Warna aplikasi dan tema grafik Plotly."""

from __future__ import annotations

import plotly.graph_objects as go

PALETTE = {
    "surface": "#FFFFFF",
    "border": "#DDE6F2",
    "border_strong": "#94A3B8",
    "ink": "#0F172A",
    "ink_secondary": "#475569",
    "primary": "#002D72",
    "accent": "#002D72",
}

CHART_COLORS = [
    "#002D72",
    "#0F766E",
    "#D4A017",
    "#0B4F9C",
    "#2563EB",
    "#B45309",
    "#1E40AF",
    "#475569",
]

NOISE_COLOR = "#7A8490"

def _axis_style(title: str) -> dict:
    return dict(
        title_text=title,
        automargin=True,
        showgrid=True,
        gridcolor="#E2E8F0",
        linecolor=PALETTE["border_strong"],
        tickfont=dict(color=PALETTE["ink_secondary"]),
        title_font=dict(color=PALETTE["ink"]),
    )

def apply_chart_theme(
    fig: go.Figure,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 430,
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=16, color=PALETTE["ink"]),
            x=0.02,
            xanchor="left",
        ),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=PALETTE["ink"]),
        colorway=CHART_COLORS,
        height=height,
        margin=dict(l=56, r=28, t=54, b=50),
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(size=11, color=PALETTE["ink"]),
        ),
    )
    fig.update_xaxes(**_axis_style(x_title))
    fig.update_yaxes(**_axis_style(y_title))
    return fig
