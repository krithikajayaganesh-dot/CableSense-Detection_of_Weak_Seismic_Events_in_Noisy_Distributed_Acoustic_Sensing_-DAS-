"""Tests for Fixed Threshold, Adaptive Threshold, and Event Postprocessing."""

from __future__ import annotations

import numpy as np

from core.adaptive_detector import AdaptiveDetectorConfig, run_adaptive_detector
from core.energy_detector import FixedEnergyConfig, run_fixed_energy_detector
from core.models import DASDataset
from core.synthetic_generator import SyntheticConfig, generate_synthetic_das


def test_detectors_on_synthetic_events() -> None:
    ds = generate_synthetic_das(
        SyntheticConfig(
            num_channels=48,
            duration_s=20.0,
            sampling_rate_hz=100.0,
            num_weak_events=1,
            num_strong_events=1,
            num_impulsive_events=0,
            weak_amplitude=0.9,
            noise_intensity=0.25,
            num_corrupted_channels=2,
            add_impulsive_disturbances=False,
            random_seed=101,
        )
    )
    res_fixed = run_fixed_energy_detector(ds, FixedEnergyConfig(threshold_multiplier=3.5))
    res_adapt = run_adaptive_detector(ds, AdaptiveDetectorConfig(sensitivity_lambda=4.0))

    assert len(res_fixed.events) >= 1
    assert len(res_adapt.events) >= 1
    assert res_fixed.runtime_s >= 0.0
    assert res_adapt.threshold.shape == res_adapt.energy.shape


def test_no_event_noise_only_recording() -> None:
    rng = np.random.default_rng(99)
    noise = rng.normal(0.0, 0.2, size=(24, 1500))
    ds = DASDataset(data=noise, sampling_rate_hz=100.0, data_category="SYNTHETIC")

    res_fixed = run_fixed_energy_detector(ds, FixedEnergyConfig(threshold_multiplier=5.0))
    res_adapt = run_adaptive_detector(ds, AdaptiveDetectorConfig(sensitivity_lambda=6.0))
    assert len(res_fixed.events) == 0
    assert len(res_adapt.events) == 0


def test_adaptive_detector_tracks_nonstationary_background() -> None:
    rng = np.random.default_rng(77)
    n_ch, n_samp = 16, 3000
    # First half low noise, second half 4x louder noise + an event in first half
    data = rng.normal(0.0, 0.2, size=(n_ch, n_samp))
    data[:, 1500:] = rng.normal(0.0, 0.9, size=(n_ch, 1500))
    # Inject event at t = 6.0 s across channels 4..12
    t = np.arange(n_samp) / 100.0
    burst = 0.9 * np.exp(-0.5 * ((t - 6.0) / 0.2) ** 2) * np.sin(2.0 * np.pi * 10.0 * (t - 6.0))
    data[4:13, :] += burst[None, :]

    ds = DASDataset(data=data, sampling_rate_hz=100.0, data_category="SYNTHETIC")
    res = run_adaptive_detector(ds, AdaptiveDetectorConfig(sensitivity_lambda=4.5, background_window_sec=4.0))
    # Threshold in louder second half should adapt upward compared to first half
    assert np.median(res.threshold[:, 400:]) > np.median(res.threshold[:, :100])
    assert any(5.0 <= e.onset_time_s <= 7.0 for e in res.events)
