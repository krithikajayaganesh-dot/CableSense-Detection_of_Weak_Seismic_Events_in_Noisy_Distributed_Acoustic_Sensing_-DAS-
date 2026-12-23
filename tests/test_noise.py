"""Tests for Noise & Data-Degradation Laboratory experiments A–F."""

from __future__ import annotations

import numpy as np

from core.noise_simulator import DegradationConfig, apply_degradation
from core.synthetic_generator import SyntheticConfig, generate_synthetic_das


def test_degradation_reproducibility_and_immutability() -> None:
    ds = generate_synthetic_das(
        SyntheticConfig(num_channels=32, duration_s=10.0, num_corrupted_channels=0, random_seed=11)
    )
    orig_copy = ds.data.copy()
    cfg = DegradationConfig(
        gaussian_sigma=0.5,
        colored_sigma=0.2,
        impulsive_rate_per_channel=2.0,
        corrupted_channel_fraction=0.15,
        random_missing_fraction=0.1,
        num_time_gaps=1,
        time_gap_duration_s=0.5,
        event_amplitude_scale=0.6,
        random_seed=2026,
    )

    deg1, rep1 = apply_degradation(ds, cfg)
    deg2, rep2 = apply_degradation(ds, cfg)

    # Original dataset must remain untouched
    assert np.allclose(ds.data, orig_copy, equal_nan=True)
    assert deg1.data_category == "DEGRADED"
    assert np.allclose(deg1.data, deg2.data, equal_nan=True)
    assert np.array_equal(deg1.validity_mask, deg2.validity_mask)
    assert rep1.missing_fraction_total > 0.1
    assert len(rep1.corrupted_channels) >= 4
    assert rep1.event_scale_applied == 0.6
