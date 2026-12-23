"""Tests for Spatial Coherence Detector (isolated spike rejection, boundary & weak events)."""

from __future__ import annotations

import numpy as np

from core.models import DASDataset
from core.spatial_detector import SpatialDetectorConfig, run_spatial_detector


def test_spatial_detector_rejects_isolated_spike_and_detects_weak_coherent_event() -> None:
    rng = np.random.default_rng(55)
    n_ch, n_samp = 40, 2500
    fs = 100.0
    t = np.arange(n_samp) / fs
    data = rng.normal(0.0, 0.25, size=(n_ch, n_samp))

    # Isolated glitch on channel 5 at t = 5.0 s (must be rejected by spatial coherence)
    data[5, 490:530] += 3.5 * np.sin(2.0 * np.pi * 12.0 * t[490:530])

    # Weak coherent propagating event across boundary channels 0..14 at t = 14.0 s
    for ch in range(0, 15):
        ta = 14.0 + ch * 0.015
        burst = 0.55 * np.exp(-0.5 * ((t - ta) / 0.25) ** 2) * np.sin(2.0 * np.pi * 10.0 * (t - ta))
        data[ch, :] += burst

    # Also mark channel 6 as dead/missing inside the coherent event to verify gap robustness
    mask = np.ones_like(data, dtype=bool)
    data[6, :] = np.nan
    mask[6, :] = False

    ds = DASDataset(data=data, sampling_rate_hz=fs, validity_mask=mask, data_category="SYNTHETIC")
    res = run_spatial_detector(
        ds,
        SpatialDetectorConfig(
            sensitivity_lambda=3.5,
            spatial_radius=4,
            min_spatial_support=0.35,
            min_supporting_channels=3,
        ),
    )

    # Isolated glitch around t=5s should not survive
    assert not any(4.0 <= e.onset_time_s <= 6.5 for e in res.events)
    # Coherent event around t=14s (including boundary ch 0) should be detected as 1 grouped event
    coherent = [e for e in res.events if 13.0 <= e.onset_time_s <= 15.0]
    assert len(coherent) == 1
    assert coherent[0].channel_start <= 2
    assert coherent[0].spatial_support >= 0.35
