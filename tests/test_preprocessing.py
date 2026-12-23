"""Tests for detrending, normalization, constant-channel handling, and mask preservation."""

from __future__ import annotations

import numpy as np

from core.models import DASDataset
from core.preprocessing import detrend_signal, normalize_signal, preprocess_dataset


def test_detrend_mean_and_linear_preserve_mask() -> None:
    t = np.arange(200, dtype=np.float64)
    data = np.vstack([5.0 + 0.1 * t, -3.0 + 0.0 * t])
    mask = np.ones_like(data, dtype=bool)
    mask[0, 50:60] = False
    data[0, 50:60] = np.nan

    det_lin = detrend_signal(data, method="linear", validity_mask=mask)
    assert np.all(np.isnan(det_lin[0, 50:60]))
    assert np.max(np.abs(det_lin[0, mask[0]])) < 1e-10

    det_mean = detrend_signal(data, method="mean", validity_mask=mask)
    assert np.mean(det_mean[1]) == pytest.approx(0.0, abs=1e-12)


def test_normalization_constant_channel_and_robust_mad() -> None:
    rng = np.random.default_rng(7)
    data = np.vstack([
        rng.normal(10.0, 2.5, size=300),
        np.full(300, 4.2),  # constant channel
    ])
    mask = np.ones_like(data, dtype=bool)
    mask[0, 10:15] = False
    data[0, 10:15] = np.nan

    z = normalize_signal(data, method="channel_zscore", validity_mask=mask)
    assert np.all(np.isnan(z[0, 10:15]))
    assert np.mean(z[0, mask[0]]) == pytest.approx(0.0, abs=1e-10)
    assert np.std(z[0, mask[0]]) == pytest.approx(1.0, abs=1e-10)
    assert np.all(z[1] == 0.0)

    rob = normalize_signal(data, method="robust_mad", validity_mask=mask)
    assert np.all(np.isfinite(rob[1]))


def test_preprocess_dataset_non_mutating() -> None:
    arr = np.ones((4, 100)) * 5.0
    ds = DASDataset(data=arr, sampling_rate_hz=100.0)
    proc = preprocess_dataset(ds, detrend_method="mean", norm_method="none")
    assert np.allclose(ds.data, 5.0)
    assert np.allclose(proc.data, 0.0)


import pytest  # noqa: E402
