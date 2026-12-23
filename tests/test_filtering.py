"""Tests for Butterworth band-pass filtering, wavelet denoising, and spectral features."""

from __future__ import annotations

import numpy as np
import pytest

from core.feature_extraction import compute_channel_spectrogram, compute_channel_spectrum
from core.filtering import bandpass_filter, fk_velocity_filter
from core.models import DASDataset
from core.wavelet_denoising import wavelet_denoise


def test_bandpass_valid_signal_attenuates_out_of_band() -> None:
    fs = 100.0
    t = np.arange(0, 10.0, 1.0 / fs)
    low_tone = np.sin(2.0 * np.pi * 0.3 * t)
    in_band = np.sin(2.0 * np.pi * 10.0 * t)
    high_tone = np.sin(2.0 * np.pi * 40.0 * t)
    sig = np.tile(low_tone + in_band + high_tone, (3, 1))

    filtered = bandpass_filter(sig, sampling_rate_hz=fs, low_hz=2.0, high_hz=20.0, order=4)
    assert filtered.shape == sig.shape
    # Check 10 Hz remains strong while 0.3 Hz & 40 Hz are attenuated
    spec = compute_channel_spectrum(DASDataset(data=filtered, sampling_rate_hz=fs), 0)
    assert 8.0 <= spec.dominant_freq_hz <= 12.0


def test_bandpass_invalid_params_and_short_signal() -> None:
    arr = np.zeros((2, 200))
    with pytest.raises(ValueError, match="less than high cutoff"):
        bandpass_filter(arr, sampling_rate_hz=100.0, low_hz=20.0, high_hz=10.0)
    with pytest.raises(ValueError, match="Nyquist"):
        bandpass_filter(arr, sampling_rate_hz=100.0, low_hz=5.0, high_hz=55.0)
    with pytest.raises(ValueError, match="positive"):
        bandpass_filter(arr, sampling_rate_hz=-10.0, low_hz=1.0, high_hz=10.0)
    with pytest.raises(ValueError, match="too short"):
        bandpass_filter(np.zeros((2, 8)), sampling_rate_hz=100.0, low_hz=2.0, high_hz=20.0, order=4)


def test_wavelet_denoising_and_spectrogram() -> None:
    rng = np.random.default_rng(12)
    t = np.arange(0, 4.0, 0.01)
    clean = np.sin(2.0 * np.pi * 8.0 * t)
    noisy = np.tile(clean, (2, 1)) + rng.normal(0.0, 0.4, size=(2, t.size))

    denoised, stats = wavelet_denoise(noisy, wavelet="db4", level=8, threshold_mode="soft")
    assert denoised.shape == noisy.shape
    assert stats.effective_level <= 8
    assert stats.rms_difference > 0

    sg = compute_channel_spectrogram(DASDataset(data=noisy, sampling_rate_hz=100.0), 0, max_freq_hz=30.0)
    assert np.max(sg.freqs_hz) <= 30.0
    assert sg.power_db.ndim == 2


def test_fk_velocity_filter_attenuates_slow_wave_preserves_fast_wave() -> None:
    fs = 100.0
    dx = 5.0
    n_ch, n_samp = 64, 500
    t = np.arange(n_samp) / fs
    x = np.arange(n_ch) * dx
    tt, xx = np.meshgrid(t, x)

    # Slow unaliased surface wave (120 m/s, 10 Hz; k=0.083 < k_nyq=0.1) vs fast seismic wave (1000 m/s, 10 Hz)
    slow_wave = np.sin(2.0 * np.pi * 10.0 * (tt - xx / 120.0))
    fast_wave = np.sin(2.0 * np.pi * 10.0 * (tt - xx / 1000.0))

    out_slow = fk_velocity_filter(slow_wave, sampling_rate_hz=fs, channel_spacing_m=dx, min_velocity_mps=250.0)
    out_fast = fk_velocity_filter(fast_wave, sampling_rate_hz=fs, channel_spacing_m=dx, min_velocity_mps=250.0)

    assert np.std(out_slow) < 0.2 * np.std(slow_wave)
    assert np.std(out_fast) > 0.8 * np.std(fast_wave)
