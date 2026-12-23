"""Discrete wavelet denoising for multichannel DAS traces using PyWavelets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple
import numpy as np

from core.models import DASDataset

try:
    import pywt

    HAS_PYWT = True
except ImportError:  # pragma: no cover
    pywt = None
    HAS_PYWT = False

ThresholdMode = Literal["soft", "hard"]


@dataclass
class WaveletDenoiseStats:
    """Diagnostic metrics comparing original and wavelet-denoised signals."""

    wavelet: str
    requested_level: int
    effective_level: int
    threshold_mode: str
    mean_threshold: float
    rms_difference: float
    relative_residual: float


def available_wavelets() -> list[str]:
    """Return common discrete orthogonal/biorthogonal wavelets suitable for seismic traces."""
    return ["db4", "db6", "db8", "sym4", "sym8", "coif3", "haar"]


def wavelet_denoise(
    data: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    threshold_mode: ThresholdMode = "soft",
    validity_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, WaveletDenoiseStats]:
    """Apply VisuShrink-style universal thresholding per channel using robust MAD noise estimation.

    Handles signals shorter than the requested decomposition level by clamping to
    `pywt.dwt_max_level`. Preserves NaNs on invalid samples.
    """
    if not HAS_PYWT:
        raise ImportError("PyWavelets (pywt) is required for wavelet denoising.")

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
    if threshold_mode not in ("soft", "hard"):
        raise ValueError(f"threshold_mode must be 'soft' or 'hard', got '{threshold_mode}'.")

    w = pywt.Wavelet(wavelet)
    n_ch, n_samp = arr.shape
    max_lvl = pywt.dwt_max_level(n_samp, w.dec_len)
    if max_lvl < 1:
        raise ValueError(
            f"Signal length {n_samp} is too short for wavelet '{wavelet}' (filter len {w.dec_len})."
        )
    eff_level = max(1, min(int(level), int(max_lvl)))

    mask = validity_mask if validity_mask is not None else np.isfinite(arr)
    out = arr.copy()
    t_idx = np.arange(n_samp, dtype=np.float64)
    thresholds: list[float] = []

    for ch in range(n_ch):
        m_ch = mask[ch]
        if not np.any(m_ch):
            out[ch, :] = np.nan
            continue
        if np.all(m_ch):
            trace = arr[ch, :]
        else:
            trace = np.interp(t_idx, t_idx[m_ch], arr[ch, m_ch])

        coeffs = pywt.wavedec(trace, w, level=eff_level, mode="symmetric")
        # Estimate noise standard deviation robustly from finest detail level (cD1)
        finest_detail = coeffs[-1]
        med = float(np.median(finest_detail))
        mad = float(np.median(np.abs(finest_detail - med)))
        sigma = mad / 0.6744897501960817
        thr = sigma * np.sqrt(2.0 * np.log(max(2, n_samp)))
        thresholds.append(float(thr))

        if thr > 0:
            denoised_coeffs = [coeffs[0]] + [
                pywt.threshold(c, thr, mode=threshold_mode) for c in coeffs[1:]
            ]
        else:
            denoised_coeffs = coeffs

        rec = pywt.waverec(denoised_coeffs, w, mode="symmetric")[:n_samp]
        if not np.all(m_ch):
            rec[~m_ch] = np.nan
        out[ch, :] = rec

    valid = mask & np.isfinite(out) & np.isfinite(arr)
    if np.any(valid):
        diff = arr[valid] - out[valid]
        rms_diff = float(np.sqrt(np.mean(diff ** 2)))
        orig_rms = float(np.sqrt(np.mean(arr[valid] ** 2)))
        rel_res = rms_diff / orig_rms if orig_rms > 1e-12 else 0.0
    else:
        rms_diff = 0.0
        rel_res = 0.0

    stats = WaveletDenoiseStats(
        wavelet=wavelet,
        requested_level=int(level),
        effective_level=eff_level,
        threshold_mode=threshold_mode,
        mean_threshold=float(np.mean(thresholds)) if thresholds else 0.0,
        rms_difference=rms_diff,
        relative_residual=rel_res,
    )
    return out, stats


def wavelet_denoise_dataset(
    dataset: DASDataset,
    wavelet: str = "db4",
    level: int = 3,
    threshold_mode: ThresholdMode = "soft",
) -> Tuple[DASDataset, WaveletDenoiseStats]:
    """Run wavelet denoising on a DASDataset and return updated dataset + statistics."""
    denoised, stats = wavelet_denoise(
        dataset.data,
        wavelet=wavelet,
        level=level,
        threshold_mode=threshold_mode,
        validity_mask=dataset.validity_mask,
    )
    meta = dict(dataset.metadata)
    meta["wavelet_denoising"] = {
        "wavelet": stats.wavelet,
        "requested_level": stats.requested_level,
        "effective_level": stats.effective_level,
        "threshold_mode": stats.threshold_mode,
        "rms_difference": stats.rms_difference,
    }
    return dataset.copy_with(data=denoised, metadata=meta), stats
