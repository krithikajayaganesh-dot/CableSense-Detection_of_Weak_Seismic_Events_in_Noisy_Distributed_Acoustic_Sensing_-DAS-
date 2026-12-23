"""Signal preprocessing operations: detrending and normalization."""

from __future__ import annotations

from typing import Literal
import numpy as np
from scipy.signal import detrend as scipy_detrend

from core.models import DASDataset

DetrendMethod = Literal["none", "mean", "linear"]
NormMethod = Literal["none", "global_zscore", "channel_zscore", "robust_mad"]


def detrend_signal(
    data: np.ndarray,
    method: DetrendMethod = "linear",
    validity_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply channel-wise detrending along the time axis while preserving missing-data masks.

    Parameters
    ----------
    data:
        2D array of shape (num_channels, num_samples).
    method:
        "none", "mean" (DC removal), or "linear" (linear trend removal).
    validity_mask:
        Boolean mask of shape (num_channels, num_samples); False entries stay NaN/untouched.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
    if method == "none":
        return arr.copy()
    if method not in ("mean", "linear"):
        raise ValueError(f"Unsupported detrend method '{method}'.")

    mask = validity_mask if validity_mask is not None else np.isfinite(arr)
    out = arr.copy()
    n_ch, n_samp = arr.shape

    if np.all(mask):
        scipy_type = "constant" if method == "mean" else "linear"
        return scipy_detrend(out, axis=1, type=scipy_type)

    for ch in range(n_ch):
        valid_idx = np.flatnonzero(mask[ch])
        if valid_idx.size == 0:
            continue
        vals = out[ch, valid_idx]
        if method == "mean" or valid_idx.size < 2:
            out[ch, valid_idx] = vals - np.mean(vals)
        else:
            # Linear regression over actual sample indices so gaps don't distort slope
            x = valid_idx.astype(np.float64)
            x_mean = np.mean(x)
            y_mean = np.mean(vals)
            denom = np.sum((x - x_mean) ** 2)
            slope = np.sum((x - x_mean) * (vals - y_mean)) / denom if denom > 0 else 0.0
            trend = y_mean + slope * (x - x_mean)
            out[ch, valid_idx] = vals - trend
        out[ch, ~mask[ch]] = np.nan

    return out


def normalize_signal(
    data: np.ndarray,
    method: NormMethod = "channel_zscore",
    validity_mask: np.ndarray | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Normalize multichannel DAS signal safely, handling constant/zero-variance channels.

    Methods:
    - "none": no scaling.
    - "global_zscore": (X - mu_global) / sigma_global across all valid samples.
    - "channel_zscore": (X[c] - mu[c]) / sigma[c] per channel (removes inter-channel amplitude scale).
    - "robust_mad": (X[c] - median[c]) / (1.4826 * MAD[c]) per channel.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.ndim}D.")
    if method == "none":
        return arr.copy()
    if method not in ("global_zscore", "channel_zscore", "robust_mad"):
        raise ValueError(f"Unsupported normalization method '{method}'.")

    mask = validity_mask if validity_mask is not None else np.isfinite(arr)
    out = np.full_like(arr, np.nan, dtype=np.float64)

    if not np.any(mask):
        return out

    if method == "global_zscore":
        valid_vals = arr[mask]
        mu = float(np.mean(valid_vals))
        sigma = float(np.std(valid_vals))
        scale = sigma if sigma > eps else 1.0
        out[mask] = (valid_vals - mu) / scale
        return out

    n_ch = arr.shape[0]
    for ch in range(n_ch):
        m_ch = mask[ch]
        if not np.any(m_ch):
            continue
        vals = arr[ch, m_ch]
        if method == "channel_zscore":
            center = float(np.mean(vals))
            sigma = float(np.std(vals))
            scale = sigma if sigma > eps else 1.0
            out[ch, m_ch] = (vals - center) / scale
        elif method == "robust_mad":
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            sigma_robust = 1.4826 * mad
            if sigma_robust <= eps:
                # Fallback to std if MAD is zero (e.g., sparse impulses) else 1.0
                std_val = float(np.std(vals))
                sigma_robust = std_val if std_val > eps else 1.0
            out[ch, m_ch] = (vals - med) / sigma_robust

    return out


def preprocess_dataset(
    dataset: DASDataset,
    detrend_method: DetrendMethod = "linear",
    norm_method: NormMethod = "none",
) -> DASDataset:
    """Apply detrending and normalization to a DASDataset, returning a new DASDataset."""
    detrended = detrend_signal(
        dataset.data,
        method=detrend_method,
        validity_mask=dataset.validity_mask,
    )
    normalized = normalize_signal(
        detrended,
        method=norm_method,
        validity_mask=dataset.validity_mask,
    )
    meta = dict(dataset.metadata)
    meta["preprocessing"] = {
        "detrend_method": detrend_method,
        "norm_method": norm_method,
    }
    return dataset.copy_with(data=normalized, metadata=meta)
