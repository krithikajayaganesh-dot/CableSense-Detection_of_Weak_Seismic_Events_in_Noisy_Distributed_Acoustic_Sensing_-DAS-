"""Zero-phase Butterworth band-pass filtering for offline multichannel DAS analysis.

Note: `sosfiltfilt` is an offline, non-causal zero-phase filter (forward + backward pass),
which preserves event arrival timing without phase distortion but cannot be applied
directly in strictly causal real-time streaming without window buffering.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
from scipy.signal import butter, sosfiltfilt

from core.data_validator import validate_filter_params
from core.models import DASDataset


def bandpass_filter(
    data: np.ndarray,
    sampling_rate_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
    validity_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply zero-phase SOS Butterworth band-pass filter along the time axis.

    Missing samples indicated by `validity_mask` are temporarily interpolated for
    filtering stability and restored as NaN in the output so missing data is never
    silently masked as valid zero measurements.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
    n_ch, n_samp = arr.shape
    validate_filter_params(sampling_rate_hz, low_hz, high_hz, order, n_samp)

    nyquist = 0.5 * float(sampling_rate_hz)
    sos = butter(
        int(order),
        [float(low_hz) / nyquist, float(high_hz) / nyquist],
        btype="bandpass",
        output="sos",
    )

    mask = validity_mask if validity_mask is not None else np.isfinite(arr)
    out = arr.copy()

    if np.all(mask):
        return sosfiltfilt(sos, out, axis=1)

    t_idx = np.arange(n_samp, dtype=np.float64)
    for ch in range(n_ch):
        m_ch = mask[ch]
        if not np.any(m_ch):
            out[ch, :] = np.nan
            continue
        if np.all(m_ch):
            out[ch, :] = sosfiltfilt(sos, out[ch, :])
        else:
            valid_x = t_idx[m_ch]
            valid_y = out[ch, m_ch]
            if valid_x.size < 2:
                out[ch, ~m_ch] = np.nan
                continue
            interp_trace = np.interp(t_idx, valid_x, valid_y)
            filtered = sosfiltfilt(sos, interp_trace)
            filtered[~m_ch] = np.nan
            out[ch, :] = filtered

    return out


def filter_dataset(
    dataset: DASDataset,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> DASDataset:
    """Filter a DASDataset and return a new DASDataset with updated metadata."""
    filtered = bandpass_filter(
        dataset.data,
        sampling_rate_hz=dataset.sampling_rate_hz,
        low_hz=low_hz,
        high_hz=high_hz,
        order=order,
        validity_mask=dataset.validity_mask,
    )
    meta = dict(dataset.metadata)
    meta["bandpass_filter"] = {
        "low_hz": float(low_hz),
        "high_hz": float(high_hz),
        "order": int(order),
        "zero_phase_offline": True,
    }
    return dataset.copy_with(data=filtered, metadata=meta)


def fk_velocity_filter(
    data: np.ndarray,
    sampling_rate_hz: float,
    channel_spacing_m: float = 10.0,
    min_velocity_mps: float = 250.0,
    taper_fraction: float = 0.2,
    validity_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply 2D frequency-wavenumber (f-k) velocity high-pass filter.

    Attenuates slow coherent noise (e.g., road traffic at 10-80 m/s) where
    |f / k| < min_velocity_mps, while preserving fast seismic body/surface waves
    (|f / k| >= min_velocity_mps) using a smooth cosine taper to limit ringing.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
    n_ch, n_samp = arr.shape
    if n_ch < 4 or n_samp < 8:
        return arr.copy()
    if sampling_rate_hz <= 0 or channel_spacing_m <= 0 or min_velocity_mps <= 0:
        raise ValueError("sampling_rate_hz, channel_spacing_m, and min_velocity_mps must be > 0.")

    mask = validity_mask if validity_mask is not None else np.isfinite(arr)
    work = arr.copy()
    if not np.all(mask):
        t_idx = np.arange(n_samp, dtype=np.float64)
        for ch in range(n_ch):
            m_ch = mask[ch]
            if not np.any(m_ch):
                work[ch, :] = 0.0
            elif not np.all(m_ch):
                work[ch, :] = np.interp(t_idx, t_idx[m_ch], work[ch, m_ch])

    # 2D FFT: axis 0 is spatial channel (k), axis 1 is time (f)
    fk_spec = np.fft.fftshift(np.fft.fft2(work))
    k_vals = np.fft.fftshift(np.fft.fftfreq(n_ch, d=float(channel_spacing_m)))  # cycles/m
    f_vals = np.fft.fftshift(np.fft.fftfreq(n_samp, d=1.0 / float(sampling_rate_hz)))  # Hz

    kk, ff = np.meshgrid(k_vals, f_vals, indexing="ij")
    abs_k = np.abs(kk)
    abs_f = np.abs(ff)

    # Apparent phase velocity v = |f / k|; k == 0 corresponds to infinite apparent velocity (keep)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_app = np.where(abs_k > 1e-12, abs_f / abs_k, np.inf)

    v_cut = float(min_velocity_mps)
    v_low = v_cut * max(0.0, 1.0 - float(taper_fraction))
    weight = np.ones_like(v_app, dtype=np.float64)
    reject = v_app <= v_low
    trans = (v_app > v_low) & (v_app < v_cut)
    weight[reject] = 0.0
    if np.any(trans):
        phase = (v_app[trans] - v_low) / max(v_cut - v_low, 1e-12)
        weight[trans] = 0.5 * (1.0 - np.cos(np.pi * phase))

    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(fk_spec * weight)))
    if not np.all(mask):
        filtered[~mask] = np.nan
    return filtered


def fk_filter_dataset(
    dataset: DASDataset,
    min_velocity_mps: float = 250.0,
    taper_fraction: float = 0.2,
) -> DASDataset:
    """Apply 2D f-k velocity filter to a DASDataset and return a new DASDataset."""
    dx = float(dataset.channel_spacing_m) if dataset.channel_spacing_m is not None else 10.0
    filtered = fk_velocity_filter(
        dataset.data,
        sampling_rate_hz=dataset.sampling_rate_hz,
        channel_spacing_m=dx,
        min_velocity_mps=min_velocity_mps,
        taper_fraction=taper_fraction,
        validity_mask=dataset.validity_mask,
    )
    meta = dict(dataset.metadata)
    meta["fk_velocity_filter"] = {
        "min_velocity_mps": float(min_velocity_mps),
        "channel_spacing_m": dx,
        "taper_fraction": float(taper_fraction),
    }
    return dataset.copy_with(data=filtered, metadata=meta)
