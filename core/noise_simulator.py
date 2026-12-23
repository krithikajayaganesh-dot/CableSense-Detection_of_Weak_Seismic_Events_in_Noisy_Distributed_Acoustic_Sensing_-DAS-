"""Noise and data-degradation laboratory for controlled robustness stress testing.

Every degradation operation returns a NEW DASDataset (marked `data_category="DEGRADED"`
unless the caller chooses to preserve category) and keeps the original dataset immutable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from scipy.signal import butter, sosfiltfilt

import config
from core.models import DASDataset, GroundTruthEvent


@dataclass
class DegradationConfig:
    """Configuration for controlled degradation experiments A–F."""

    # Experiment A: Additive Gaussian noise
    gaussian_sigma: float = 0.0
    # Experiment B: Colored (low-frequency / correlated) noise
    colored_sigma: float = 0.0
    colored_cutoff_hz: float = 10.0
    # Experiment C: Impulsive single-channel disturbances
    impulsive_rate_per_channel: float = 0.0  # probability or count multiplier
    impulsive_amplitude: float = 4.0
    impulsive_channel_fraction: float = 0.05
    # Experiment D: Corrupted channels
    corrupted_channel_fraction: float = 0.0  # dead, noisy, saturated, intermittent
    # Experiment E: Missing data
    random_missing_fraction: float = 0.0
    num_time_gaps: int = 0
    time_gap_duration_s: float = 1.0
    missing_channel_interval_fraction: float = 0.0
    # Experiment F: Weak-event challenge (scales ground-truth event regions or synthetic signal component)
    event_amplitude_scale: float = 1.0
    random_seed: Optional[int] = config.DEFAULT_RANDOM_SEED


@dataclass
class DegradationReport:
    """Summary of degradations applied to a dataset."""

    corrupted_channels: Dict[int, str] = field(default_factory=dict)
    missing_fraction_total: float = 0.0
    added_noise_rms: float = 0.0
    event_scale_applied: float = 1.0


def apply_degradation(
    dataset: DASDataset,
    cfg: Optional[DegradationConfig] = None,
) -> tuple[DASDataset, DegradationReport]:
    """Apply controlled noise, channel corruption, data gaps, and weak-event scaling.

    Original dataset is never mutated. Missing samples are stored as NaN AND tracked in
    `validity_mask` so downstream algorithms distinguish missing values from zero measurements.
    """
    if cfg is None:
        cfg = DegradationConfig()

    rng = np.random.default_rng(cfg.random_seed)
    n_ch, n_samp = dataset.data.shape
    fs = float(dataset.sampling_rate_hz)

    out = dataset.data.copy()
    mask = (
        dataset.validity_mask.copy()
        if dataset.validity_mask is not None
        else np.isfinite(out)
    )
    valid_vals = out[mask]
    ref_std = float(np.std(valid_vals)) if valid_vals.size > 0 else 1.0
    if ref_std < 1e-12:
        ref_std = 1.0

    # Experiment F: Weak-event challenge
    # If ground-truth annotations exist, scale down localized signal anomalies inside GT windows
    # relative to baseline channel median so background noise remains intact while events weaken.
    gt_events: List[GroundTruthEvent] = []
    scale = float(np.clip(cfg.event_amplitude_scale, 0.05, 5.0))
    if abs(scale - 1.0) > 1e-6 and dataset.ground_truth_events:
        # Estimate background level outside event windows
        ev_mask = np.zeros((n_ch, n_samp), dtype=bool)
        for ev in dataset.ground_truth_events:
            s_i = max(0, int(np.floor(ev.onset_time_s * fs)))
            e_i = min(n_samp, int(np.ceil(ev.end_time_s * fs)))
            c0 = max(0, ev.channel_start)
            c1 = min(n_ch - 1, ev.channel_end)
            ev_mask[c0 : c1 + 1, s_i:e_i] = True
            gt_events.append(
                GroundTruthEvent(
                    event_id=ev.event_id,
                    onset_time_s=ev.onset_time_s,
                    end_time_s=ev.end_time_s,
                    channel_start=ev.channel_start,
                    channel_end=ev.channel_end,
                    event_type=ev.event_type,
                    amplitude=ev.amplitude * scale,
                    dominant_freq_hz=ev.dominant_freq_hz,
                    apparent_velocity_mps=ev.apparent_velocity_mps,
                    notes=ev.notes,
                )
            )
        # Scale event-window residual above background noise estimate
        bg_mask = mask & (~ev_mask)
        bg_std = float(np.std(out[bg_mask])) if np.any(bg_mask) else ref_std
        # Attenuate coherent signal excess inside event region while preserving background noise floor
        for ch in range(n_ch):
            m_ev = ev_mask[ch] & mask[ch]
            if not np.any(m_ev):
                continue
            bg_ch = out[ch, mask[ch] & (~ev_mask[ch])]
            noise_repl = (
                rng.normal(0.0, float(np.std(bg_ch)) if bg_ch.size > 10 else bg_std, size=int(np.sum(m_ev)))
            )
            # Blend attenuated original event sample with background noise
            out[ch, m_ev] = scale * out[ch, m_ev] + (1.0 - scale) * noise_repl
    else:
        gt_events = list(dataset.ground_truth_events)

    added_noise = np.zeros_like(out)

    # Experiment A: Gaussian noise injection
    if cfg.gaussian_sigma > 0:
        added_noise += rng.normal(0.0, float(cfg.gaussian_sigma) * ref_std, size=(n_ch, n_samp))

    # Experiment B: Colored (low-frequency / spatially correlated) noise
    if cfg.colored_sigma > 0 and n_samp >= 16:
        white = rng.normal(0.0, 1.0, size=(n_ch, n_samp))
        cutoff = min(0.42 * fs, max(0.5, float(cfg.colored_cutoff_hz)))
        sos = butter(2, cutoff / (0.5 * fs), btype="low", output="sos")
        colored = sosfiltfilt(sos, white, axis=1)
        c_std = float(np.std(colored))
        if c_std > 1e-12:
            colored = colored / c_std
        added_noise += float(cfg.colored_sigma) * ref_std * colored

    out = np.where(mask, out + added_noise, out)
    added_noise_rms = float(np.sqrt(np.mean(added_noise[mask] ** 2))) if np.any(mask) else 0.0

    # Experiment C: Impulsive single-channel disturbances
    if cfg.impulsive_rate_per_channel > 0 and n_ch > 0 and n_samp > 10:
        n_imp_ch = max(1, int(round(cfg.impulsive_channel_fraction * n_ch)))
        imp_channels = rng.choice(n_ch, size=min(n_ch, n_imp_ch), replace=False)
        n_spikes = max(1, int(round(cfg.impulsive_rate_per_channel)))
        for ch in imp_channels:
            spike_indices = rng.integers(0, n_samp, size=n_spikes)
            for idx in spike_indices:
                if mask[ch, idx]:
                    sign = 1.0 if rng.random() > 0.5 else -1.0
                    out[ch, idx] += sign * float(cfg.impulsive_amplitude) * ref_std

    # Experiment D: Corrupted channels (dead, noisy, saturated, intermittent)
    corrupted_map: Dict[int, str] = {}
    if cfg.corrupted_channel_fraction > 0 and n_ch > 0:
        n_corr = max(1, int(round(np.clip(cfg.corrupted_channel_fraction, 0.0, 0.9) * n_ch)))
        corr_channels = rng.choice(n_ch, size=min(n_ch, n_corr), replace=False)
        modes = ("dead", "high_noise", "saturated", "intermittent")
        for i, ch_np in enumerate(corr_channels):
            ch = int(ch_np)
            mode = modes[i % len(modes)]
            corrupted_map[ch] = mode
            if mode == "dead":
                out[ch, :] = np.nan
                mask[ch, :] = False
            elif mode == "high_noise":
                out[ch, mask[ch]] += rng.normal(
                    0.0, 5.0 * ref_std, size=int(np.sum(mask[ch]))
                )
            elif mode == "saturated":
                clip_lvl = 0.8 * ref_std
                out[ch, mask[ch]] = np.clip(out[ch, mask[ch]] * 10.0, -clip_lvl, clip_lvl)
            elif mode == "intermittent":
                # Drop alternating blocks
                block = max(10, n_samp // 10)
                for start in range(0, n_samp, 2 * block):
                    end = min(n_samp, start + block)
                    out[ch, start:end] = np.nan
                    mask[ch, start:end] = False

    # Experiment E: Missing data (random samples, continuous time gaps, channel intervals)
    if cfg.random_missing_fraction > 0:
        drop_prob = float(np.clip(cfg.random_missing_fraction, 0.0, 0.95))
        drop_rand = rng.random((n_ch, n_samp)) < drop_prob
        out[drop_rand] = np.nan
        mask[drop_rand] = False

    if cfg.num_time_gaps > 0 and n_samp > 4:
        gap_len = max(1, min(n_samp // 2, int(round(cfg.time_gap_duration_s * fs))))
        for _ in range(int(cfg.num_time_gaps)):
            g0 = int(rng.integers(0, max(1, n_samp - gap_len + 1)))
            g1 = min(n_samp, g0 + gap_len)
            out[:, g0:g1] = np.nan
            mask[:, g0:g1] = False

    if cfg.missing_channel_interval_fraction > 0 and n_ch > 2:
        n_miss_ch = max(1, int(round(np.clip(cfg.missing_channel_interval_fraction, 0.0, 0.8) * n_ch)))
        c0 = int(rng.integers(0, max(1, n_ch - n_miss_ch + 1)))
        out[c0 : c0 + n_miss_ch, :] = np.nan
        mask[c0 : c0 + n_miss_ch, :] = False

    missing_frac = float(np.mean(~mask))
    meta = dict(dataset.metadata)
    meta["degradation"] = {
        "original_source": dataset.source_name,
        "original_category": dataset.data_category,
        "gaussian_sigma": cfg.gaussian_sigma,
        "colored_sigma": cfg.colored_sigma,
        "impulsive_channel_fraction": cfg.impulsive_channel_fraction,
        "corrupted_channel_fraction": cfg.corrupted_channel_fraction,
        "random_missing_fraction": cfg.random_missing_fraction,
        "num_time_gaps": cfg.num_time_gaps,
        "missing_channel_interval_fraction": cfg.missing_channel_interval_fraction,
        "event_amplitude_scale": scale,
        "random_seed": cfg.random_seed,
        "corrupted_channels": corrupted_map,
    }

    degraded_ds = dataset.copy_with(
        data=out,
        validity_mask=mask,
        ground_truth_events=gt_events,
        data_category="DEGRADED",
        source_name=f"{dataset.source_name} [DEGRADED]",
        metadata=meta,
    )
    report = DegradationReport(
        corrupted_channels=corrupted_map,
        missing_fraction_total=missing_frac,
        added_noise_rms=added_noise_rms,
        event_scale_applied=scale,
    )
    return degraded_ds, report
