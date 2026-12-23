"""Interactive Plotly waveform, multi-trace wiggle, and energy-threshold plots."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from core.models import DASDataset, DetectedEvent, GroundTruthEvent


def _base_layout(title: str, height: int = 360) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=15, color=config.THEME["text_primary"])),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=height,
        margin=dict(l=55, r=25, t=45, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )


def _downsample_1d(t: np.ndarray, y: np.ndarray, max_points: int = config.MAX_WAVEFORM_SAMPLES) -> Tuple[np.ndarray, np.ndarray]:
    if t.size <= max_points:
        return t, y
    step = max(1, int(np.ceil(t.size / max_points)))
    return t[::step], y[::step]


def plot_single_waveform(
    dataset: DASDataset,
    channel_idx: int,
    time_range: Optional[Tuple[float, float]] = None,
    detected_events: Optional[List[DetectedEvent]] = None,
    ground_truth_events: Optional[List[GroundTruthEvent]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Plot a single channel's waveform with optional ground-truth and detection markers."""
    t = dataset.time_axis_s if dataset.time_axis_s is not None else np.arange(dataset.num_samples) / dataset.sampling_rate_hz
    y = dataset.data[channel_idx]
    if dataset.validity_mask is not None:
        y = np.where(dataset.validity_mask[channel_idx], y, np.nan)

    if time_range is not None:
        sel = (t >= time_range[0]) & (t <= time_range[1])
        t_sub, y_sub = t[sel], y[sel]
    else:
        t_sub, y_sub = t, y

    t_p, y_p = _downsample_1d(t_sub, y_sub)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_p,
            y=y_p,
            mode="lines",
            name=f"Channel {channel_idx}",
            line=dict(color=config.THEME["cyan"], width=1.4),
            connectgaps=False,
        )
    )

    if ground_truth_events:
        for ev in ground_truth_events:
            if ev.channel_start <= channel_idx <= ev.channel_end:
                fig.add_vrect(
                    x0=ev.onset_time_s,
                    x1=ev.end_time_s,
                    fillcolor="rgba(16, 185, 129, 0.16)",
                    line_width=1,
                    line_dash="dash",
                    line_color=config.THEME["green"],
                    annotation_text=ev.event_id,
                    annotation_position="top left",
                )

    if detected_events:
        for ev in detected_events:
            if ev.channel_start <= channel_idx <= ev.channel_end:
                fig.add_vrect(
                    x0=ev.onset_time_s,
                    x1=ev.end_time_s,
                    fillcolor="rgba(139, 92, 246, 0.20)",
                    line_width=1.5,
                    line_color=config.THEME["violet"],
                    annotation_text=ev.event_id,
                    annotation_position="bottom left",
                )

    fig.update_layout(
        **_base_layout(title or f"Waveform — Channel {channel_idx} ({dataset.data_category})"),
        xaxis_title="Time (s)",
        yaxis_title=f"Amplitude ({dataset.units})",
    )
    return fig


def plot_waveform_comparison(
    original: DASDataset,
    processed: DASDataset,
    channel_idx: int,
    time_range: Optional[Tuple[float, float]] = None,
    orig_label: str = "Original",
    proc_label: str = "Processed",
) -> go.Figure:
    """Overlay original and processed/degraded waveforms for a selected channel."""
    t = original.time_axis_s if original.time_axis_s is not None else np.arange(original.num_samples) / original.sampling_rate_hz
    y0 = np.where(original.validity_mask[channel_idx], original.data[channel_idx], np.nan) if original.validity_mask is not None else original.data[channel_idx]
    y1 = np.where(processed.validity_mask[channel_idx], processed.data[channel_idx], np.nan) if processed.validity_mask is not None else processed.data[channel_idx]

    if time_range is not None:
        sel = (t >= time_range[0]) & (t <= time_range[1])
        t = t[sel]
        y0 = y0[sel]
        y1 = y1[sel]

    t0, y0_p = _downsample_1d(t, y0)
    t1, y1_p = _downsample_1d(t, y1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t0,
            y=y0_p,
            mode="lines",
            name=orig_label,
            line=dict(color=config.THEME["text_secondary"], width=1.1),
            opacity=0.75,
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t1,
            y=y1_p,
            mode="lines",
            name=proc_label,
            line=dict(color=config.THEME["cyan"], width=1.6),
            connectgaps=False,
        )
    )
    fig.update_layout(
        **_base_layout(f"Channel {channel_idx}: {orig_label} vs {proc_label}"),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
    )
    return fig


def plot_multichannel_wiggle(
    dataset: DASDataset,
    center_channel: int,
    radius: int = 5,
    time_range: Optional[Tuple[float, float]] = None,
) -> go.Figure:
    """Plot stacked normalized waveforms across neighboring channels around an event."""
    c0 = max(0, center_channel - radius)
    c1 = min(dataset.num_channels - 1, center_channel + radius)
    t = dataset.time_axis_s if dataset.time_axis_s is not None else np.arange(dataset.num_samples) / dataset.sampling_rate_hz

    if time_range is not None:
        sel = (t >= time_range[0]) & (t <= time_range[1])
        t_sub = t[sel]
    else:
        sel = slice(None)
        t_sub = t

    fig = go.Figure()
    # Scale traces relative to median RMS across selected channels
    sub_block = dataset.data[c0 : c1 + 1, sel]
    finite_vals = sub_block[np.isfinite(sub_block)]
    scale = float(np.percentile(np.abs(finite_vals), 98)) if finite_vals.size > 0 else 1.0
    if scale < 1e-12:
        scale = 1.0

    for ch in range(c0, c1 + 1):
        y = dataset.data[ch, sel]
        if dataset.validity_mask is not None:
            y = np.where(dataset.validity_mask[ch, sel], y, np.nan)
        t_p, y_p = _downsample_1d(t_sub, ch + 0.45 * (y / scale), max_points=2500)
        color = config.THEME["violet"] if ch == center_channel else config.THEME["cyan"]
        fig.add_trace(
            go.Scatter(
                x=t_p,
                y=y_p,
                mode="lines",
                name=f"Ch {ch}",
                line=dict(color=color, width=1.6 if ch == center_channel else 1.0),
                showlegend=False,
                connectgaps=False,
            )
        )

    fig.update_layout(
        **_base_layout(f"Neighboring Channel Gather (Ch {c0}–{c1}, center={center_channel})", height=400),
        xaxis_title="Time (s)",
        yaxis_title="Channel Index (+ normalized amplitude)",
    )
    return fig


def plot_energy_and_threshold(
    frame_times_s: np.ndarray,
    energy: np.ndarray,
    threshold: np.ndarray,
    detection_mask: np.ndarray,
    channel_idx: int,
    detector_name: str,
) -> go.Figure:
    """Plot short-time energy E[n], adaptive/fixed threshold theta[n], and triggers."""
    e_ch = energy[channel_idx]
    thr_ch = threshold[channel_idx]
    det_ch = detection_mask[channel_idx]

    fig = make_subplots(rows=1, cols=1)
    fig.add_trace(
        go.Scatter(
            x=frame_times_s,
            y=e_ch,
            mode="lines",
            name="Short-Time Energy E[n]",
            line=dict(color=config.THEME["cyan"], width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frame_times_s,
            y=thr_ch,
            mode="lines",
            name="Threshold θ[n]",
            line=dict(color=config.THEME["amber"], width=1.8, dash="dash"),
        )
    )
    if np.any(det_ch):
        fig.add_trace(
            go.Scatter(
                x=frame_times_s[det_ch],
                y=e_ch[det_ch],
                mode="markers",
                name="Triggered Frames",
                marker=dict(color=config.THEME["red"], size=6),
            )
        )

    fig.update_layout(
        **_base_layout(f"{detector_name} — Energy vs Threshold (Channel {channel_idx})", height=320),
        xaxis_title="Time (s)",
        yaxis_title="Short-Time Energy",
    )
    return fig
