"""Performance evaluation bar charts and stress-test sweep plots."""

from __future__ import annotations

from typing import Dict
import pandas as pd
import plotly.graph_objects as go

import config
from core.metrics import EvaluationMetrics


def plot_metrics_bar_chart(metrics_by_detector: Dict[str, EvaluationMetrics]) -> go.Figure:
    """Grouped bar chart comparing Precision, Recall, and F1 across detectors."""
    detectors = list(metrics_by_detector.keys())
    precision = [metrics_by_detector[d].precision or 0.0 for d in detectors]
    recall = [metrics_by_detector[d].recall or 0.0 for d in detectors]
    f1 = [metrics_by_detector[d].f1_score or 0.0 for d in detectors]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Precision", x=detectors, y=precision, marker_color=config.THEME["cyan"]))
    fig.add_trace(go.Bar(name="Recall", x=detectors, y=recall, marker_color=config.THEME["blue"]))
    fig.add_trace(go.Bar(name="F1 Score", x=detectors, y=f1, marker_color=config.THEME["violet"]))

    fig.update_layout(
        barmode="group",
        title=dict(
            text="Detector Performance Comparison (Precision / Recall / F1)",
            font=dict(size=15, color=config.THEME["text_primary"]),
        ),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=350,
        margin=dict(l=55, r=25, t=55, b=45),
        yaxis=dict(title="Score", range=[0, 1.08]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_sweep_curve(
    sweep_df: pd.DataFrame,
    metric_col: str,
    x_label: str,
    title: str,
) -> go.Figure:
    """Plot how a performance metric evolves across a degradation parameter sweep."""
    fig = go.Figure()
    color_map = {
        "Fixed Threshold": config.THEME["amber"],
        "Adaptive Threshold": config.THEME["blue"],
        "Adaptive + Spatial": config.THEME["violet"],
    }
    if not sweep_df.empty:
        for det_name, grp in sweep_df.groupby("Detector"):
            grp_sorted = grp.sort_values("sweep_value")
            fig.add_trace(
                go.Scatter(
                    x=grp_sorted["sweep_value"],
                    y=grp_sorted[metric_col],
                    mode="lines+markers",
                    name=str(det_name),
                    line=dict(color=color_map.get(str(det_name), config.THEME["cyan"]), width=2.2),
                    marker=dict(size=7),
                )
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=config.THEME["text_primary"])),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=340,
        margin=dict(l=55, r=25, t=45, b=45),
        xaxis_title=x_label,
        yaxis_title=metric_col,
        yaxis=dict(range=[0, 1.08]) if metric_col in ("Precision", "Recall", "F1 Score") else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig
