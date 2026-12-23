"""Frequency-domain, time-frequency, and short-time energy feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.signal import spectrogram as scipy_spectrogram
from scipy.signal import welch

from core.models import DASDataset


@dataclass
class SpectrumResult:
    """Container for FFT magnitude spectrum and Welch PSD of a channel."""

    freqs_hz: np.ndarray
    fft_magnitude: np.ndarray
    psd_freqs_hz: np.ndarray
    psd_power: np.ndarray
    dominant_freq_hz: float


@dataclass
class SpectrogramResult:
    """Container for STFT spectrogram representation."""

    times_s: np.ndarray
    freqs_hz: np.ndarray
    power_db: np.ndarray


def _clean_trace(trace: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Interpolate non-finite/masked samples on a 1D trace for spectral calculations."""
    y = np.asarray(trace, dtype=np.float64)
    valid = np.isfinite(y) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(y))
    if not np.any(valid):
        return np.zeros_like(y)
    if np.all(valid):
        return y
    x = np.arange(y.size, dtype=np.float64)
    return np.interp(x, x[valid], y[valid])


def compute_channel_spectrum(
    dataset: DASDataset,
    channel_idx: int,
    nperseg: Optional[int] = None,
) -> SpectrumResult:
    """Compute one-sided FFT magnitude spectrum and Welch PSD for a single channel."""
    if channel_idx < 0 or channel_idx >= dataset.num_channels:
        raise IndexError(f"Channel index {channel_idx} out of range [0, {dataset.num_channels - 1}].")

    mask = dataset.validity_mask[channel_idx] if dataset.validity_mask is not None else None
    trace = _clean_trace(dataset.data[channel_idx], mask)
    trace = trace - np.mean(trace)
    n = trace.size
    fs = float(dataset.sampling_rate_hz)

    window = np.hanning(n)
    fft_vals = np.fft.rfft(trace * window)
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Coherent gain correction for Hann window
    fft_mag = (2.0 / max(1.0, np.sum(window))) * np.abs(fft_vals)

    seg = min(n, nperseg if nperseg is not None else max(64, min(512, n // 4)))
    psd_freqs, psd_pow = welch(trace, fs=fs, nperseg=seg)

    if psd_pow.size > 1:
        dom_idx = int(np.argmax(psd_pow[1:])) + 1
        dom_freq = float(psd_freqs[dom_idx])
    else:
        dom_freq = 0.0

    return SpectrumResult(
        freqs_hz=fft_freqs,
        fft_magnitude=fft_mag,
        psd_freqs_hz=psd_freqs,
        psd_power=psd_pow,
        dominant_freq_hz=dom_freq,
    )


def compute_channel_spectrogram(
    dataset: DASDataset,
    channel_idx: int,
    window_sec: float = 1.0,
    overlap_fraction: float = 0.75,
    max_freq_hz: Optional[float] = None,
) -> SpectrogramResult:
    """Compute time-frequency spectrogram (in dB) for a selected channel."""
    if channel_idx < 0 or channel_idx >= dataset.num_channels:
        raise IndexError(f"Channel index {channel_idx} out of range [0, {dataset.num_channels - 1}].")

    fs = float(dataset.sampling_rate_hz)
    mask = dataset.validity_mask[channel_idx] if dataset.validity_mask is not None else None
    trace = _clean_trace(dataset.data[channel_idx], mask)

    nperseg = max(16, min(trace.size, int(round(window_sec * fs))))
    noverlap = min(nperseg - 1, max(0, int(round(overlap_fraction * nperseg))))

    freqs, times, sxx = scipy_spectrogram(
        trace,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        mode="psd",
    )

    if max_freq_hz is not None and max_freq_hz > 0:
        keep = freqs <= float(max_freq_hz)
        freqs = freqs[keep]
        sxx = sxx[keep, :]

    power_db = 10.0 * np.log10(np.maximum(sxx, 1e-18))
    return SpectrogramResult(times_s=times, freqs_hz=freqs, power_db=power_db)


def compute_short_time_energy(
    data: np.ndarray,
    sampling_rate_hz: float,
    window_sec: float = 0.4,
    hop_sec: float = 0.05,
    validity_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized short-time energy E[c, frame] = (1/N_valid) sum x^2.

    Returns:
        energy: shape (num_channels, num_frames)
        frame_times_s: center time of each frame in seconds
        frame_valid: boolean mask of shape (num_channels, num_frames) indicating >= 50% valid samples
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive.")

    n_ch, n_samp = arr.shape
    win_len = max(2, int(round(window_sec * sampling_rate_hz)))
    win_len = min(win_len, n_samp)
    hop_len = max(1, int(round(hop_sec * sampling_rate_hz)))

    mask = (
        np.asarray(validity_mask, dtype=bool) & np.isfinite(arr)
        if validity_mask is not None
        else np.isfinite(arr)
    )

    sq = np.where(mask, arr * arr, 0.0)
    valid_int = mask.astype(np.float64)

    # Cumulative sums along time axis for O(N) sliding window energy regardless of window_sec
    csum_sq = np.concatenate([np.zeros((n_ch, 1), dtype=np.float64), np.cumsum(sq, axis=1)], axis=1)
    csum_cnt = np.concatenate([np.zeros((n_ch, 1), dtype=np.float64), np.cumsum(valid_int, axis=1)], axis=1)

    starts = np.arange(0, max(1, n_samp - win_len + 1), hop_len)
    ends = starts + win_len

    win_sum_sq = csum_sq[:, ends] - csum_sq[:, starts]
    win_cnt = csum_cnt[:, ends] - csum_cnt[:, starts]

    min_valid = max(1.0, 0.5 * win_len)
    frame_valid = win_cnt >= min_valid
    energy = np.where(frame_valid, win_sum_sq / np.maximum(win_cnt, 1.0), 0.0)
    frame_times_s = (starts + 0.5 * win_len) / float(sampling_rate_hz)

    return energy, frame_times_s, frame_valid
