"""Time-frequency spectrogram plotting."""

from __future__ import annotations

import plotly.graph_objects as go

import config
from core.feature_extraction import SpectrogramResult


def plot_spectrogram(spec: SpectrogramResult, channel_idx: int) -> go.Figure:
    """Render STFT spectrogram in decibels for the selected channel."""
    fig = go.Figure(
        data=go.Heatmap(
            x=spec.times_s,
            y=spec.freqs_hz,
            z=spec.power_db,
            colorscale="Viridis",
            colorbar=dict(title=dict(text="Power (dB)")),
            hovertemplate="Time: %{x:.2f} s<br>Freq: %{y:.2f} Hz<br>Power: %{z:.1f} dB<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Time-Frequency Spectrogram — Channel {channel_idx}",
            font=dict(size=15, color=config.THEME["text_primary"]),
        ),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=360,
        margin=dict(l=55, r=25, t=45, b=45),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
    )
    return fig
