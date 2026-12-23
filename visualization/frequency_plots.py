"""Frequency-domain FFT magnitude and Welch PSD visualizations."""

from __future__ import annotations

from typing import Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config
from core.feature_extraction import SpectrumResult


def plot_spectrum_comparison(
    orig_spec: SpectrumResult,
    proc_spec: Optional[SpectrumResult] = None,
    channel_idx: int = 0,
) -> go.Figure:
    """Plot FFT magnitude spectrum and Welch PSD (log scale) comparing original vs processed."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("FFT Magnitude Spectrum", "Welch Power Spectral Density (PSD)"),
    )

    fig.add_trace(
        go.Scatter(
            x=orig_spec.freqs_hz,
            y=orig_spec.fft_magnitude,
            mode="lines",
            name="Original FFT",
            line=dict(color=config.THEME["text_secondary"], width=1.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=orig_spec.psd_freqs_hz,
            y=orig_spec.psd_power,
            mode="lines",
            name="Original PSD",
            line=dict(color=config.THEME["text_secondary"], width=1.2),
        ),
        row=1,
        col=2,
    )

    if proc_spec is not None:
        fig.add_trace(
            go.Scatter(
                x=proc_spec.freqs_hz,
                y=proc_spec.fft_magnitude,
                mode="lines",
                name="Processed FFT",
                line=dict(color=config.THEME["cyan"], width=1.6),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=proc_spec.psd_freqs_hz,
                y=proc_spec.psd_power,
                mode="lines",
                name="Processed PSD",
                line=dict(color=config.THEME["blue"], width=1.8),
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(type="log", row=1, col=2, title_text="PSD (power/Hz)")
    fig.update_yaxes(title_text="Magnitude", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", row=1, col=2)

    fig.update_layout(
        title=dict(
            text=f"Frequency-Domain Analysis — Channel {channel_idx}",
            font=dict(size=15, color=config.THEME["text_primary"]),
        ),
        template="plotly_dark",
        paper_bgcolor=config.THEME["bg_secondary"],
        plot_bgcolor=config.THEME["bg_primary"],
        font=dict(color=config.THEME["text_primary"]),
        height=360,
        margin=dict(l=55, r=25, t=65, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
    )
    return fig
