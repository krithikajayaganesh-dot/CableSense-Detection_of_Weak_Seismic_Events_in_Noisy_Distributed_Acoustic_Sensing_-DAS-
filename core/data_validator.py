"""Data quality and parameter validation utilities for CableSense."""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from core.models import DASDataset, ValidationReport


def validate_das_dataset(
    dataset: DASDataset,
    filter_low_hz: Optional[float] = None,
    filter_high_hz: Optional[float] = None,
    filter_order: int = 4,
) -> ValidationReport:
    """Validate array shape, finite values, sampling rate, channel integrity, and filter compatibility."""
    errors: List[str] = []
    warnings: List[str] = []

    arr = dataset.data
    if arr is None or arr.size == 0:
        errors.append("Signal array is empty.")
        return ValidationReport(is_valid=False, errors=errors, warnings=warnings, valid_sample_fraction=0.0)

    if arr.ndim != 2:
        errors.append(
            f"Expected a 2D array with shape (num_channels, num_samples), got {arr.ndim}D shape {arr.shape}."
        )
        return ValidationReport(is_valid=False, errors=errors, warnings=warnings, valid_sample_fraction=0.0)

    n_ch, n_samp = arr.shape
    if n_ch < 1 or n_samp < 2:
        errors.append(f"Insufficient array dimensions {arr.shape}; need at least 1 channel and 2 samples.")

    if dataset.sampling_rate_hz is None or not np.isfinite(dataset.sampling_rate_hz) or dataset.sampling_rate_hz <= 0:
        errors.append(f"Invalid sampling rate: {dataset.sampling_rate_hz} Hz. Must be > 0.")

    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)
    num_nan = int(np.sum(nan_mask))
    num_inf = int(np.sum(inf_mask))

    if dataset.validity_mask is not None:
        if dataset.validity_mask.shape != arr.shape:
            errors.append(
                f"Validity mask shape {dataset.validity_mask.shape} does not match data shape {arr.shape}."
            )
            num_missing_mask = 0
            valid_frac = 0.0
        else:
            num_missing_mask = int(np.sum(~dataset.validity_mask))
            valid_frac = float(np.mean(dataset.validity_mask))
    else:
        num_missing_mask = num_nan + num_inf
        valid_frac = float(np.mean(np.isfinite(arr)))

    if num_nan > 0:
        warnings.append(f"Detected {num_nan} NaN sample(s); preserved in validity mask.")
    if num_inf > 0:
        warnings.append(f"Detected {num_inf} Inf sample(s); preserved in validity mask.")
    if num_missing_mask > (num_nan + num_inf):
        warnings.append(
            f"Validity mask marks {num_missing_mask} missing/corrupted sample(s) "
            f"({100.0 * (1.0 - valid_frac):.2f}% of recording)."
        )

    constant_channels: List[int] = []
    zero_channels: List[int] = []
    mask = dataset.validity_mask if (dataset.validity_mask is not None and dataset.validity_mask.shape == arr.shape) else np.isfinite(arr)

    for ch in range(n_ch):
        ch_vals = arr[ch, mask[ch]]
        if ch_vals.size == 0:
            constant_channels.append(ch)
            continue
        if np.all(ch_vals == 0.0):
            zero_channels.append(ch)
            constant_channels.append(ch)
        elif np.ptp(ch_vals) < 1e-15:
            constant_channels.append(ch)

    if zero_channels:
        warnings.append(f"{len(zero_channels)} channel(s) contain strictly zero valid values.")
    non_zero_const = [c for c in constant_channels if c not in zero_channels]
    if non_zero_const:
        warnings.append(f"{len(non_zero_const)} channel(s) are constant (zero variance).")

    # Minimum samples for zero-phase SOS filtering (padlen = 3 * (2 * n_sections + 1))
    min_filter_samples = max(12, 3 * (filter_order + 1) + 1)
    if n_samp < min_filter_samples:
        warnings.append(
            f"Recording has only {n_samp} samples; band-pass filtering of order {filter_order} "
            f"typically requires at least {min_filter_samples} samples."
        )

    if filter_low_hz is not None and filter_high_hz is not None and dataset.sampling_rate_hz > 0:
        nyquist = 0.5 * dataset.sampling_rate_hz
        if filter_low_hz <= 0 or filter_high_hz <= 0:
            errors.append("Filter cutoff frequencies must be strictly positive.")
        elif filter_low_hz >= filter_high_hz:
            errors.append(
                f"Low cutoff ({filter_low_hz} Hz) must be strictly less than high cutoff ({filter_high_hz} Hz)."
            )
        elif filter_high_hz >= nyquist:
            errors.append(
                f"High cutoff ({filter_high_hz} Hz) must be below Nyquist frequency ({nyquist:.2f} Hz)."
            )

    if dataset.inferred_fields:
        warnings.append(
            "Inferred metadata (not verified from file): " + ", ".join(dataset.inferred_fields)
        )

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        num_nan=num_nan,
        num_inf=num_inf,
        num_missing_mask=num_missing_mask,
        constant_channels=constant_channels,
        zero_channels=zero_channels,
        valid_sample_fraction=valid_frac,
    )


def validate_filter_params(
    sampling_rate_hz: float,
    low_hz: float,
    high_hz: float,
    order: int,
    num_samples: int,
) -> None:
    """Raise ValueError with a clear message if band-pass filter settings are invalid."""
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError(f"Sampling rate must be positive, got {sampling_rate_hz}.")
    nyquist = 0.5 * sampling_rate_hz
    if low_hz <= 0 or high_hz <= 0:
        raise ValueError(f"Cutoff frequencies must be > 0 Hz (got low={low_hz}, high={high_hz}).")
    if low_hz >= high_hz:
        raise ValueError(f"Low cutoff ({low_hz} Hz) must be less than high cutoff ({high_hz} Hz).")
    if high_hz >= nyquist:
        raise ValueError(
            f"High cutoff ({high_hz} Hz) must be strictly less than Nyquist ({nyquist:.3f} Hz)."
        )
    if order < 1 or order > 12:
        raise ValueError(f"Filter order must be between 1 and 12, got {order}.")
    # scipy sosfiltfilt default padlen is 3 * (2 * n_sections + 1 - min(...)) = 3 * (order + 1)
    min_samples = 3 * (order + 1) + 2
    if num_samples < min_samples:
        raise ValueError(
            f"Signal has {num_samples} samples, too short for order-{order} zero-phase filtering "
            f"(minimum required: {min_samples} samples)."
        )
