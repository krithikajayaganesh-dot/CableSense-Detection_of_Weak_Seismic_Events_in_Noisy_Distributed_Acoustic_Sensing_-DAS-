"""Interactive 2D channel-time heatmaps and channel health visualizations."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import plotly.graph_objects as go

import config
from core.models import DASDataset, DetectedEvent, GroundTruthEvent


def plot_das_heatmap(
    dataset: DASDataset,
    channel_range: Optional[Tuple[int, int]] = None,
    time_range: Optional[Tuple[float, float]] = None,
    detected_events: Optional[List[DetectedEvent]] = None,
    ground_truth_events: Optional[List[GroundTruthEvent]] = None,
    title: Optional[str] = None,
    height: int = 470,
) -> go.Figure:
    """Render a downsampled channel-vs-time heatmap (time horizontal, channel vertical)."""
    n_ch, n_samp = dataset.shape if hasattr(dataset, "shape") else (dataset.num_channels, dataset.num_samples)
    t_axis = dataset.time_axis_s if dataset.time_axis_s is not None else np.arange(n_samp) / dataset.sampling_rate_hz

    c0 = 0 if channel_range is None else max(0, int(channel_range[0]))
    c1 = n_ch - 1 if channel_range is None else min(n_ch - 1, int(channel_range[1]))
    if c1 < c0:
        c0, c1 = 0, n_ch - 1

    if time_range is not None:
        t_idx = np.flatnonzero((t_axis >= time_range[0]) & (t_axis <= time_range[1]))
        if t_idx.size < 2:
            t_idx = np.arange(n_samp)
    else:
        t_idx = np.arange(n_samp)

    ch_step = max(1, int(np.ceil((c1 - c0 + 1) / config.MAX_HEATMAP_CHANNELS)))
    t_step = max(1, int(np.ceil(t_idx.size / config.MAX_HEATMAP_SAMPLES)))

    ch_sel = np.arange(c0, c1 + 1, ch_step)
    t_sel = t_idx[::t_step]

    z = dataset.data[np.ix_(ch_sel, t_sel)]
    if dataset.validity_mask is not None:
        m = dataset.validity_mask[np.ix_(ch_sel, t_sel)]
        z = np.where(m, z, np.nan)

    finite = z[np.isfinite(z)]
    if finite.size > 0:
        vmax = float(np.percentile(np.abs(finite), 98.5))
        if vmax < 1e-12:
            vmax = float(np.max(np.abs(finite))) or 1.0
    else:
        vmax = 1.0

    fig = go.Figure(
        data=go.Heatmap(
            x=t_axis[t_sel],
            y=ch_sel,
            z=z,
            zmin=-vmax,
            zmax=vmax,
            colorscale="RdBu_r",
            colorbar=dict(title=dict(text="Amplitude")),
            hovertemplate="Time: %{x:.2f} s<br>Channel: %{y}<br>Amp: %{z:.4f}<extra></extra>",
        )
    )

    if ground_truth_events:
        for ev in ground_truth_events:
            fig.add_shape(
                type="rect",
                x0=ev.onset_time_s,
                x1=ev.end_time_s,
                y0=ev.channel_start,
                y1=ev.channel_end,
                line=dict(color=config.THEME["green"], width=2, dash="dash"),
                fillcolor="rgba(16, 185, 129, 0.06)",
            )
            fig.add_annotation(
                x=ev.onset_time_s,
                y=min(c1, ev.channel_end),
                text=f"GT:{ev.event_id}",
                showarrow=False,
                font=dict(color=config.THEME["green"], size=10),
                yshift=8,
            )

    if detected_events:
        for ev in detected_events:
            fig.add_shape(
                type="rect",
                x0=ev.onset_time_s,
                x1=ev.end_time_s,
                y0=ev.channel_start,
                y1=ev.channel_end,
                line=dict(color=config.THEME["violet"], width=2),
                fillcolor="rgba(139, 92, 246, 0.08)",
            )
            fig.add_annotation(
                x=ev.onset_time_s,
                y=max(c0, ev.channel_start),
                text=ev.event_id,
                showarrow=False,
                font=dict(color="#DDD6FE", size=10),
                yshift=-8,
            )

    fig.update_layout(
        title=dict(
            text=title or f"DAS Channel-Time Heatmap [{dataset.data_category}]",
            font=dict(size=15, color=config.THEME["text_primary"]),
        ),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=height,
        margin=dict(l=60, r=25, t=45, b=45),
        xaxis_title="Time (s)",
        yaxis_title="Channel Index",
    )
    return fig


def plot_channel_failure_map(dataset: DASDataset) -> go.Figure:
    """Plot per-channel valid sample percentage and RMS amplitude diagnostics."""
    n_ch = dataset.num_channels
    channels = np.arange(n_ch)
    mask = dataset.validity_mask if dataset.validity_mask is not None else np.isfinite(dataset.data)
    valid_pct = 100.0 * np.mean(mask, axis=1)

    rms = np.zeros(n_ch, dtype=np.float64)
    for ch in range(n_ch):
        vals = dataset.data[ch, mask[ch]]
        rms[ch] = float(np.sqrt(np.mean(vals ** 2))) if vals.size > 0 else 0.0

    colors = [
        config.THEME["red"] if vp < 50.0 else (config.THEME["amber"] if vp < 99.0 else config.THEME["cyan"])
        for vp in valid_pct
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=channels,
            y=valid_pct,
            marker_color=colors,
            name="Valid Samples (%)",
            hovertemplate="Ch %{x}<br>Valid: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Channel Validity & Data-Gap Map", font=dict(size=15, color=config.THEME["text_primary"])),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=290,
        margin=dict(l=55, r=25, t=45, b=45),
        xaxis_title="Channel Index",
        yaxis_title="Valid Samples (%)",
        yaxis=dict(range=[0, 105]),
    )
    return fig
