"""Plotly visualization modules for CableSense."""

from visualization.waveform_plots import (
    plot_energy_and_threshold,
    plot_multichannel_wiggle,
    plot_single_waveform,
    plot_waveform_comparison,
)
from visualization.heatmap import plot_channel_failure_map, plot_das_heatmap
from visualization.frequency_plots import plot_spectrum_comparison
from visualization.spectrogram import plot_spectrogram
from visualization.comparison_plots import (
    plot_detector_timeline_comparison,
    plot_spatial_support_map,
)
from visualization.evaluation_plots import plot_metrics_bar_chart, plot_sweep_curve

__all__ = [
    "plot_channel_failure_map",
    "plot_das_heatmap",
    "plot_detector_timeline_comparison",
    "plot_energy_and_threshold",
    "plot_metrics_bar_chart",
    "plot_multichannel_wiggle",
    "plot_single_waveform",
    "plot_spatial_support_map",
    "plot_spectrogram",
    "plot_spectrum_comparison",
    "plot_sweep_curve",
    "plot_waveform_comparison",
]
