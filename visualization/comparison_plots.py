"""Detector comparison timelines and spatial coherence maps."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import plotly.graph_objects as go

import config
from core.energy_detector import DetectionResult
from core.models import GroundTruthEvent


def plot_detector_timeline_comparison(
    results_by_name: Dict[str, DetectionResult],
    ground_truth: List[GroundTruthEvent],
    duration_s: float,
) -> go.Figure:
    """Display event intervals detected by all three detectors alongside ground truth."""
    fig = go.Figure()

    rows = []
    if ground_truth:
        rows.append(("Ground Truth", ground_truth, config.THEME["green"]))

    color_map = {
        "Fixed Threshold": config.THEME["amber"],
        "Adaptive Threshold": config.THEME["blue"],
        "Adaptive + Spatial": config.THEME["violet"],
    }
    for name, res in results_by_name.items():
        rows.append((name, res.events, color_map.get(name, config.THEME["cyan"])))

    y_labels = [r[0] for r in rows]
    for y_idx, (label, ev_list, color) in enumerate(rows):
        for ev in ev_list:
            hover = (
                f"{label}: {ev.event_id}<br>"
                f"Time: {ev.onset_time_s:.2f}–{ev.end_time_s:.2f} s<br>"
                f"Channels: {ev.channel_start}–{ev.channel_end}"
            )
            fig.add_trace(
                go.Scatter(
                    x=[ev.onset_time_s, ev.end_time_s],
                    y=[y_idx, y_idx],
                    mode="lines+markers",
                    line=dict(color=color, width=10),
                    marker=dict(size=8, color=color),
                    name=label,
                    legendgroup=label,
                    showlegend=False,
                    hovertext=hover,
                    hoverinfo="text",
                )
            )

    fig.update_layout(
        title=dict(
            text="Event Detection Timeline Comparison",
            font=dict(size=15, color=config.THEME["text_primary"]),
        ),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=260,
        margin=dict(l=140, r=25, t=45, b=45),
        xaxis=dict(title="Time (s)", range=[0, max(1.0, duration_s)]),
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(y_labels))),
            ticktext=y_labels,
            range=[-0.6, max(0.6, len(y_labels) - 0.4)],
        ),
    )
    return fig


def plot_spatial_support_map(result: DetectionResult) -> go.Figure:
    """Plot spatial neighborhood support S(c, t) across channels and time frames."""
    if result.spatial_support is None:
        supp = result.detection_mask.astype(float)
    else:
        supp = result.spatial_support

    ch_step = max(1, int(np.ceil(supp.shape[0] / config.MAX_HEATMAP_CHANNELS)))
    t_step = max(1, int(np.ceil(supp.shape[1] / config.MAX_HEATMAP_SAMPLES)))
    ch_idx = np.arange(0, supp.shape[0], ch_step)
    t_idx = np.arange(0, supp.shape[1], t_step)

    fig = go.Figure(
        data=go.Heatmap(
            x=result.frame_times_s[t_idx],
            y=ch_idx,
            z=supp[np.ix_(ch_idx, t_idx)],
            zmin=0.0,
            zmax=1.0,
            colorscale="Cividis",
            colorbar=dict(title=dict(text="Support S(c,t)")),
        )
    )
    fig.update_layout(
        title=dict(
            text="Spatial Coherence Support Map S(c, t)",
            font=dict(size=15, color=config.THEME["text_primary"]),
        ),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=360,
        margin=dict(l=60, r=25, t=45, b=45),
        xaxis_title="Time (s)",
        yaxis_title="Channel Index",
    )
    return fig
