"""Physically motivated synthetic multichannel DAS data generator.

IMPORTANT: Generated signals are simplified SYNTHETIC seismic-like waveforms
for controlled signal-processing experiments and are NOT real earthquake recordings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from scipy.signal import butter, sosfiltfilt

import config
from core.models import DASDataset, GroundTruthEvent


@dataclass
class SyntheticConfig:
    """Configuration parameters for generating synthetic multichannel DAS recordings."""

    num_channels: int = config.DEFAULT_NUM_CHANNELS
    duration_s: float = config.DEFAULT_DURATION_S
    sampling_rate_hz: float = config.DEFAULT_SAMPLING_RATE_HZ
    channel_spacing_m: float = config.DEFAULT_CHANNEL_SPACING_M
    num_weak_events: int = 2
    num_strong_events: int = 1
    num_impulsive_events: int = 1
    weak_amplitude: float = 0.55
    strong_amplitude: float = 1.8
    impulsive_amplitude: float = 1.2
    event_freq_hz: float = 10.0
    event_duration_s: float = 1.2
    apparent_velocity_mps: float = 1200.0
    noise_intensity: float = 0.35
    noise_type: str = "mixed"  # "gaussian", "colored", "mixed"
    num_corrupted_channels: int = 6
    add_baseline_drift: bool = True
    add_machinery_interference: bool = True
    add_impulsive_disturbances: bool = True
    random_seed: Optional[int] = config.DEFAULT_RANDOM_SEED


def _ricker_wavelet(t_rel: np.ndarray, freq_hz: float) -> np.ndarray:
    """Compute zero-phase Ricker (Mexican hat) wavelet centered at t_rel = 0."""
    a = np.pi * freq_hz * t_rel
    a2 = a * a
    return (1.0 - 2.0 * a2) * np.exp(-a2)


def _gabor_burst(t_rel: np.ndarray, freq_hz: float, duration_s: float) -> np.ndarray:
    """Compute Gaussian-modulated sinusoidal seismic-like burst."""
    sigma = max(0.05, duration_s / 4.0)
    envelope = np.exp(-0.5 * (t_rel / sigma) ** 2)
    return envelope * np.sin(2.0 * np.pi * freq_hz * t_rel)


def generate_synthetic_das(cfg: Optional[SyntheticConfig] = None) -> DASDataset:
    """Generate a synthetic 2D DAS matrix X[channel, time] with ground-truth annotations.

    Propagation follows a simplified linear moveout model:
        t_arrival(c) = t0 + |x(c) - x0| / v_apparent
    """
    if cfg is None:
        cfg = SyntheticConfig()

    if cfg.num_channels < 2:
        raise ValueError("num_channels must be at least 2.")
    if cfg.sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive.")
    if cfg.duration_s <= 1.0:
        raise ValueError("duration_s must be > 1.0 s.")

    rng = np.random.default_rng(cfg.random_seed)
    n_ch = int(cfg.num_channels)
    fs = float(cfg.sampling_rate_hz)
    n_samp = int(round(cfg.duration_s * fs))
    t = np.arange(n_samp, dtype=np.float64) / fs
    x_coords = np.arange(n_ch, dtype=np.float64) * float(cfg.channel_spacing_m)

    # Channel-specific sensitivity variability (realistic fiber coupling variation)
    channel_gain = rng.uniform(0.75, 1.25, size=(n_ch, 1))

    # 1. Background noise generation
    white = rng.normal(0.0, 1.0, size=(n_ch, n_samp))
    if cfg.noise_type == "gaussian":
        noise = cfg.noise_intensity * white
    elif cfg.noise_type in ("colored", "mixed"):
        # Low-frequency colored (1/f-like) noise via cumulative lowpass filtering
        sos = butter(2, min(0.35 * fs, 12.0) / (0.5 * fs), btype="low", output="sos")
        colored = sosfiltfilt(sos, white, axis=1)
        colored /= max(1e-8, float(np.std(colored)))
        if cfg.noise_type == "colored":
            noise = cfg.noise_intensity * colored
        else:
            noise = cfg.noise_intensity * (0.65 * white + 0.55 * colored)
    else:
        raise ValueError(f"Unsupported noise_type '{cfg.noise_type}'. Choose gaussian, colored, or mixed.")

    # Non-stationary noise modulation (simulating passing traffic or changing background)
    env_mod = 1.0 + 0.35 * np.sin(2.0 * np.pi * t / max(8.0, cfg.duration_s * 0.45))[None, :]
    signal = noise * env_mod * channel_gain

    # 2. Slow baseline drift
    if cfg.add_baseline_drift:
        drift_freq = rng.uniform(0.02, 0.08, size=(n_ch, 1))
        drift_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_ch, 1))
        drift_amp = cfg.noise_intensity * rng.uniform(0.3, 0.9, size=(n_ch, 1))
        signal += drift_amp * np.sin(2.0 * np.pi * drift_freq * t[None, :] + drift_phase)

    # 3. Optional periodic machinery-like interference on a subset of channels
    if cfg.add_machinery_interference and n_ch >= 10:
        mach_center = int(rng.integers(max(4, n_ch // 6), max(5, 5 * n_ch // 6)))
        mach_half = max(3, n_ch // 20)
        mach_ch = np.arange(max(0, mach_center - mach_half), min(n_ch, mach_center + mach_half))
        mach_freq = min(0.4 * fs, 18.5)
        spatial_taper = np.exp(-0.5 * ((mach_ch - mach_center) / max(1.0, mach_half / 2.0)) ** 2)[:, None]
        # Narrowband continuous tone on localized channels
        signal[mach_ch, :] += (
            0.25 * cfg.noise_intensity * spatial_taper * np.sin(2.0 * np.pi * mach_freq * t[None, :])
        )

    # 4. Localized single-channel impulsive disturbances (non-seismic glitches)
    if cfg.add_impulsive_disturbances:
        n_glitches = max(2, n_ch // 40)
        for _ in range(n_glitches):
            g_ch = int(rng.integers(0, n_ch))
            g_idx = int(rng.integers(int(0.05 * n_samp), max(int(0.06 * n_samp) + 1, int(0.95 * n_samp))))
            g_width = max(2, int(0.03 * fs))
            s_idx = max(0, g_idx - g_width)
            e_idx = min(n_samp, g_idx + g_width + 1)
            t_local = t[s_idx:e_idx] - t[g_idx]
            signal[g_ch, s_idx:e_idx] += (
                2.5 * max(0.3, cfg.noise_intensity) * np.exp(-0.5 * (t_local / 0.015) ** 2)
            )

    # 5. Inject propagating seismic-like events with spaced onset times
    total_events = cfg.num_weak_events + cfg.num_strong_events + cfg.num_impulsive_events
    ground_truth: List[GroundTruthEvent] = []
    if total_events > 0:
        # Space events across [3.0 s, duration - 3.0 s] to avoid boundary truncation
        margin_s = min(3.0, 0.12 * cfg.duration_s)
        usable_start = margin_s
        usable_end = max(usable_start + 1.0, cfg.duration_s - margin_s)
        base_times = np.linspace(usable_start, usable_end, total_events, endpoint=False)
        jitter_scale = 0.25 * (usable_end - usable_start) / max(1, total_events)
        event_times = np.clip(
            base_times + rng.uniform(-jitter_scale, jitter_scale, size=total_events),
            usable_start,
            usable_end,
        )
        event_specs = (
            [("weak_seismic", cfg.weak_amplitude, cfg.event_freq_hz, cfg.event_duration_s)] * cfg.num_weak_events
            + [("strong_seismic", cfg.strong_amplitude, cfg.event_freq_hz * 0.85, cfg.event_duration_s * 1.15)]
            * cfg.num_strong_events
            + [("impulsive_seismic", cfg.impulsive_amplitude, min(0.4 * fs, cfg.event_freq_hz * 1.6), max(0.35, cfg.event_duration_s * 0.45))]
            * cfg.num_impulsive_events
        )
        rng.shuffle(event_specs)

        v_app = max(100.0, float(cfg.apparent_velocity_mps))
        event_counter = 1
        for t0, (ev_type, amp, f_hz, dur_s) in sorted(zip(event_times, event_specs), key=lambda x: x[0]):
            f_hz = min(f_hz, 0.42 * fs)
            # Choose spatial extent (at least 18 channels or 30% of cable)
            span_ch = int(rng.integers(max(12, int(0.25 * n_ch)), max(14, int(0.75 * n_ch)) + 1))
            span_ch = min(span_ch, n_ch)
            ch_start = int(rng.integers(0, max(1, n_ch - span_ch + 1)))
            ch_end = ch_start + span_ch - 1
            src_ch = int(rng.integers(ch_start, ch_end + 1))
            x0 = x_coords[src_ch]

            ch_indices = np.arange(ch_start, ch_end + 1)
            t_arrival = t0 + np.abs(x_coords[ch_indices] - x0) / v_app

            # Spatial amplitude decay away from closest point on cable
            dist_norm = np.abs(ch_indices - src_ch) / max(1.0, 0.5 * span_ch)
            spatial_amp = amp * (0.55 + 0.45 * np.exp(-0.5 * dist_norm ** 2))

            for idx_local, ch in enumerate(ch_indices):
                ta = t_arrival[idx_local]
                t_rel = t - (ta + 0.5 * dur_s)
                if ev_type == "impulsive_seismic":
                    wf = _ricker_wavelet(t_rel, f_hz)
                else:
                    wf = _gabor_burst(t_rel, f_hz, dur_s)
                # Apply channel gain so signal-to-noise reflects cable variability
                signal[ch, :] += spatial_amp[idx_local] * float(channel_gain[ch, 0]) * wf

            ev_onset = float(np.min(t_arrival))
            ev_end = float(np.max(t_arrival) + dur_s)
            ev_end = min(cfg.duration_s, ev_end)
            ground_truth.append(
                GroundTruthEvent(
                    event_id=f"SYN-{event_counter:02d}",
                    onset_time_s=ev_onset,
                    end_time_s=ev_end,
                    channel_start=ch_start,
                    channel_end=ch_end,
                    event_type=ev_type,
                    amplitude=float(amp),
                    dominant_freq_hz=float(f_hz),
                    apparent_velocity_mps=float(v_app),
                    notes="SYNTHETIC seismic-like propagating burst",
                )
            )
            event_counter += 1

    # 6. Simulate corrupted channels in baseline synthetic recording if requested
    validity_mask = np.ones((n_ch, n_samp), dtype=bool)
    corrupted_channels: List[int] = []
    if cfg.num_corrupted_channels > 0 and n_ch > 4:
        n_corr = min(int(cfg.num_corrupted_channels), max(1, n_ch // 4))
        corrupted_channels = [int(c) for c in rng.choice(n_ch, size=n_corr, replace=False)]
        for i, ch in enumerate(corrupted_channels):
            mode = i % 3
            if mode == 0:
                # Dead channel (marked invalid)
                signal[ch, :] = np.nan
                validity_mask[ch, :] = False
            elif mode == 1:
                # High-noise corrupted channel
                signal[ch, :] += rng.normal(0.0, max(1.5, 4.0 * cfg.noise_intensity), size=n_samp)
            else:
                # Short missing segment
                g0 = int(rng.integers(0, max(1, n_samp - int(2.0 * fs))))
                g1 = min(n_samp, g0 + int(1.5 * fs))
                signal[ch, g0:g1] = np.nan
                validity_mask[ch, g0:g1] = False

    metadata = {
        "synthetic": True,
        "simulation_disclaimer": (
            "SYNTHETIC DATA: Simplified linear-moveout acoustic/seismic-like simulation. "
            "Not an actual earthquake or field DAS recording."
        ),
        "random_seed": cfg.random_seed,
        "noise_intensity": cfg.noise_intensity,
        "noise_type": cfg.noise_type,
        "apparent_velocity_mps": cfg.apparent_velocity_mps,
        "corrupted_channels": corrupted_channels,
    }

    return DASDataset(
        data=signal,
        sampling_rate_hz=fs,
        channel_spacing_m=cfg.channel_spacing_m,
        channel_coordinates_m=x_coords,
        time_axis_s=t,
        units="synthetic strain-rate (a.u.)",
        source_name=f"Synthetic DAS ({n_ch}ch x {n_samp}s @ {fs:.0f}Hz, seed={cfg.random_seed})",
        data_category="SYNTHETIC",
        validity_mask=validity_mask,
        ground_truth_events=ground_truth,
        metadata=metadata,
        inferred_fields=[],
    )
