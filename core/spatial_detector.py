"""Detector C: Adaptive local-noise threshold enhanced with spatial coherence.

Combines per-channel adaptive background estimation with neighborhood spatial
support S(c, t) across valid neighboring channels (with optional moveout lag tolerance).
Note: Spatial coherence rejects isolated single-channel spikes and improves SNR on
weak propagating events, but does not by itself prove a seismic origin (traffic or
other coherent surface waves can also produce spatial support).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

import config
from core.adaptive_detector import compute_adaptive_threshold
from core.energy_detector import DetectionResult
from core.event_postprocessing import group_detections_to_events
from core.feature_extraction import compute_short_time_energy
from core.models import DASDataset


@dataclass
class SpatialDetectorConfig:
    """Configuration for adaptive + spatially coherent event detection."""

    window_sec: float = config.DEFAULT_WINDOW_SEC
    hop_sec: float = config.DEFAULT_HOP_SEC
    background_window_sec: float = config.DEFAULT_ADAPTIVE_BG_WINDOW_SEC
    sensitivity_lambda: float = 3.8  # slightly more sensitive per-channel since spatial check rejects isolated FPs
    spatial_radius: int = config.DEFAULT_SPATIAL_RADIUS
    min_spatial_support: float = config.DEFAULT_SPATIAL_MIN_SUPPORT
    min_supporting_channels: int = 3
    moveout_lag_sec: float = 0.25
    use_xcorr_coherence: bool = False
    use_mad_scale_correction: bool = True
    censor_event_frames: bool = True
    min_threshold_floor: float = 1e-8
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC
    merge_gap_sec: float = config.DEFAULT_MERGE_GAP_SEC
    max_channel_gap: int = 3


def compute_spatial_support(
    temporal_score: np.ndarray,
    frame_valid: np.ndarray,
    spatial_radius: int,
    lag_frames: int = 0,
) -> np.ndarray:
    """Compute spatial neighborhood support S(c, t) = (1/|N_valid(c)|) sum_{j in N(c)} D_lag(j, t).

    Uses a temporal max-filter of half-width `lag_frames` so propagating events
    with moveout across neighboring channels still reinforce one another, while
    ignoring invalid/dead channels in the denominator.
    """
    n_ch, n_frames = temporal_score.shape
    if spatial_radius <= 0 or n_ch <= 1:
        return np.where(frame_valid, temporal_score, 0.0)

    # Allow +/- lag_frames temporal tolerance for finite apparent wave velocity across N(c)
    if lag_frames > 0:
        lagged = maximum_filter1d(temporal_score, size=2 * lag_frames + 1, axis=1, mode="nearest")
    else:
        lagged = temporal_score

    lagged_valid = np.where(frame_valid, lagged, 0.0)
    valid_float = frame_valid.astype(np.float64)

    win_ch = 2 * int(spatial_radius) + 1
    # Sum over spatial neighborhood along channel axis (zero-padded at cable ends)
    sum_score = uniform_filter1d(lagged_valid, size=win_ch, axis=0, mode="constant", cval=0.0) * win_ch
    sum_valid = uniform_filter1d(valid_float, size=win_ch, axis=0, mode="constant", cval=0.0) * win_ch

    # Exclude self channel when computing neighbor support if enough neighbors exist,
    # or include self gently: here we follow S(c, t) over N(c) excluding dead channels
    support = np.where(sum_valid > 0.5, sum_score / np.maximum(sum_valid, 1.0), 0.0)
    return np.clip(support, 0.0, 1.0)


def _compute_local_xcorr_coherence(
    data: np.ndarray,
    validity_mask: np.ndarray,
    frame_times_s: np.ndarray,
    sampling_rate_hz: float,
    window_sec: float,
    max_lag_sec: float = 0.15,
) -> np.ndarray:
    """Lightweight lag-tolerant normalized cross-correlation with immediate valid neighbors."""
    n_ch, n_samp = data.shape
    n_frames = frame_times_s.size
    if n_ch < 2 or n_frames == 0:
        return np.ones((n_ch, n_frames), dtype=np.float64)

    win_len = max(8, int(round(window_sec * sampling_rate_hz)))
    max_lag = max(1, int(round(max_lag_sec * sampling_rate_hz)))
    half_win = win_len // 2

    clean = np.where(validity_mask, data, 0.0)
    coherence = np.zeros((n_ch, n_frames), dtype=np.float64)

    for f_idx, t_s in enumerate(frame_times_s):
        center = int(round(t_s * sampling_rate_hz))
        s = max(0, center - half_win)
        e = min(n_samp, center + half_win)
        if e - s < 6:
            continue
        seg = clean[:, s:e]
        seg = seg - np.mean(seg, axis=1, keepdims=True)
        norms = np.sqrt(np.sum(seg * seg, axis=1))
        # Compare channel c with c+1 across small lags
        best_corr = np.zeros(n_ch, dtype=np.float64)
        for lag in range(-max_lag, max_lag + 1):
            if lag == 0:
                num = np.sum(seg[:-1] * seg[1:], axis=1)
                denom = norms[:-1] * norms[1:]
            elif lag > 0:
                num = np.sum(seg[:-1, lag:] * seg[1:, :-lag], axis=1)
                denom = norms[:-1] * norms[1:]
            else:
                k = -lag
                num = np.sum(seg[:-1, :-k] * seg[1:, k:], axis=1)
                denom = norms[:-1] * norms[1:]
            c_pair = np.where(denom > 1e-12, np.abs(num) / np.maximum(denom, 1e-12), 0.0)
            best_corr[:-1] = np.maximum(best_corr[:-1], c_pair)
            best_corr[1:] = np.maximum(best_corr[1:], c_pair)
        coherence[:, f_idx] = best_corr

    return coherence


def run_spatial_detector(
    dataset: DASDataset,
    cfg: Optional[SpatialDetectorConfig] = None,
) -> DetectionResult:
    """Run Detector C: Adaptive local-noise threshold + neighborhood spatial coherence."""
    if cfg is None:
        cfg = SpatialDetectorConfig()

    t0 = time.perf_counter()
    energy, frame_times_s, frame_valid = compute_short_time_energy(
        dataset.data,
        sampling_rate_hz=dataset.sampling_rate_hz,
        window_sec=cfg.window_sec,
        hop_sec=cfg.hop_sec,
        validity_mask=dataset.validity_mask,
    )
    frame_dt_s = float(np.median(np.diff(frame_times_s))) if frame_times_s.size > 1 else cfg.hop_sec

    threshold, bg_est, mad_eff = compute_adaptive_threshold(
        energy=energy,
        frame_valid=frame_valid,
        frame_dt_s=frame_dt_s,
        background_window_sec=cfg.background_window_sec,
        sensitivity_lambda=cfg.sensitivity_lambda,
        use_mad_scale_correction=cfg.use_mad_scale_correction,
        censor_event_frames=cfg.censor_event_frames,
        min_threshold_floor=cfg.min_threshold_floor,
    )

    # Soft temporal evidence in [0, 1] around adaptive threshold (allows weak coherent channels to contribute)
    z_score = (energy - bg_est) / np.maximum(mad_eff, 1e-12)
    z_norm = np.clip((z_score - 0.65 * cfg.sensitivity_lambda) / max(1.0, 0.8 * cfg.sensitivity_lambda), 0.0, 1.0)
    temporal_trigger = frame_valid & (energy > threshold)
    # Give triggered frames strong score, sub-threshold weak frames partial evidence
    temporal_evidence = np.where(temporal_trigger, np.maximum(0.6, z_norm), 0.45 * z_norm)
    temporal_evidence = np.where(frame_valid, temporal_evidence, 0.0)

    lag_frames = max(0, int(round(cfg.moveout_lag_sec / max(frame_dt_s, 1e-9))))
    spatial_supp = compute_spatial_support(
        temporal_score=temporal_evidence,
        frame_valid=frame_valid,
        spatial_radius=cfg.spatial_radius,
        lag_frames=lag_frames,
    )

    if cfg.use_xcorr_coherence:
        mask = dataset.validity_mask if dataset.validity_mask is not None else np.isfinite(dataset.data)
        xcorr = _compute_local_xcorr_coherence(
            dataset.data,
            mask,
            frame_times_s,
            dataset.sampling_rate_hz,
            window_sec=cfg.window_sec,
        )
        spatial_supp = 0.7 * spatial_supp + 0.3 * xcorr

    # Combine adaptive temporal exceedance OR strong spatial coherence + moderate temporal evidence
    det_mask = frame_valid & (
        ((energy > threshold) & (spatial_supp >= cfg.min_spatial_support))
        | ((z_score >= 0.75 * cfg.sensitivity_lambda) & (spatial_supp >= max(0.55, cfg.min_spatial_support + 0.15)))
    )

    temporal_conf = np.where(det_mask, np.clip(z_score / (cfg.sensitivity_lambda + 4.0), 0.25, 1.0), 0.0)

    min_ch = min(cfg.min_supporting_channels, max(1, dataset.num_channels))
    events = group_detections_to_events(
        det_mask=det_mask,
        energy=energy,
        frame_times_s=frame_times_s,
        detector_name="Adaptive + Spatial",
        temporal_confidence=temporal_conf,
        spatial_support=spatial_supp,
        min_duration_sec=cfg.min_duration_sec,
        merge_gap_sec=cfg.merge_gap_sec,
        max_channel_gap=cfg.max_channel_gap,
        min_channels_per_event=min_ch,
        window_half_sec=0.5 * cfg.window_sec,
    )

    runtime_s = time.perf_counter() - t0
    return DetectionResult(
        detector_name="Adaptive + Spatial",
        events=events,
        energy=energy,
        threshold=threshold,
        detection_mask=det_mask,
        frame_times_s=frame_times_s,
        runtime_s=runtime_s,
        temporal_confidence=temporal_conf,
        spatial_support=spatial_supp,
        metadata={
            "background_median": bg_est,
            "mad_effective": mad_eff,
            "spatial_radius": cfg.spatial_radius,
            "min_spatial_support": cfg.min_spatial_support,
            "use_xcorr_coherence": cfg.use_xcorr_coherence,
        },
    )
