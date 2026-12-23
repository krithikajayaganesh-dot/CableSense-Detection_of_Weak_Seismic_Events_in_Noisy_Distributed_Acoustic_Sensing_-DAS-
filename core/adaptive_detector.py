"""Detector B: Adaptive local-noise threshold detector using rolling median and MAD."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Tuple
import numpy as np
from scipy.ndimage import median_filter

import config
from core.energy_detector import DetectionResult
from core.event_postprocessing import group_detections_to_events
from core.feature_extraction import compute_short_time_energy
from core.models import DASDataset


@dataclass
class AdaptiveDetectorConfig:
    """Configuration for adaptive rolling median + MAD local-noise detector."""

    window_sec: float = config.DEFAULT_WINDOW_SEC
    hop_sec: float = config.DEFAULT_HOP_SEC
    background_window_sec: float = config.DEFAULT_ADAPTIVE_BG_WINDOW_SEC
    sensitivity_lambda: float = config.DEFAULT_ADAPTIVE_LAMBDA
    use_mad_scale_correction: bool = True
    censor_event_frames: bool = True
    min_threshold_floor: float = 1e-8
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC
    merge_gap_sec: float = config.DEFAULT_MERGE_GAP_SEC
    max_channel_gap: int = 3


def compute_adaptive_threshold(
    energy: np.ndarray,
    frame_valid: np.ndarray,
    frame_dt_s: float,
    background_window_sec: float = 6.0,
    sensitivity_lambda: float = 4.5,
    use_mad_scale_correction: bool = True,
    censor_event_frames: bool = True,
    min_threshold_floor: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local background median B[c, n], MAD[c, n], and adaptive threshold theta[c, n].

    Formula:
        theta[c, n] = max(floor, B[c, n] + lambda * scale * MAD[c, n])

    To prevent candidate events from inflating the local noise estimate, a two-pass
    censoring step masks initial high-energy excursions and interpolates background
    before computing the final rolling median and MAD.
    """
    n_ch, n_frames = energy.shape
    bg_frames = max(5, int(round(background_window_sec / max(frame_dt_s, 1e-9))))
    if bg_frames % 2 == 0:
        bg_frames += 1
    bg_frames = min(bg_frames, max(3, n_frames if n_frames % 2 == 1 else n_frames - 1))

    # Fill invalid frames with channel median before rolling median so gaps do not pull B down to 0
    work = energy.copy()
    for ch in range(n_ch):
        v = frame_valid[ch]
        if not np.any(v):
            work[ch, :] = 0.0
        elif not np.all(v):
            med_ch = float(np.median(work[ch, v]))
            work[ch, ~v] = med_ch

    # Pass 1: initial rolling median and MAD with reflect boundary handling
    bg_1 = median_filter(work, size=(1, bg_frames), mode="reflect")
    mad_1 = median_filter(np.abs(work - bg_1), size=(1, bg_frames), mode="reflect")
    scale_factor = 1.4826 if use_mad_scale_correction else 1.0

    if censor_event_frames and n_frames >= 7:
        # Censor frames strongly exceeding Pass-1 background so large events don't contaminate B & MAD
        sigma_1 = np.maximum(scale_factor * mad_1, min_threshold_floor)
        prelim_outliers = work > (bg_1 + 3.0 * sigma_1)
        if np.any(prelim_outliers):
            censored = work.copy()
            x_idx = np.arange(n_frames, dtype=np.float64)
            for ch in range(n_ch):
                keep = frame_valid[ch] & (~prelim_outliers[ch])
                if np.sum(keep) >= 2:
                    censored[ch, ~keep] = np.interp(x_idx[~keep], x_idx[keep], work[ch, keep])
                elif np.any(frame_valid[ch]):
                    censored[ch, ~frame_valid[ch]] = float(np.median(work[ch, frame_valid[ch]]))
            bg = median_filter(censored, size=(1, bg_frames), mode="reflect")
            mad = median_filter(np.abs(censored - bg), size=(1, bg_frames), mode="reflect")
        else:
            bg, mad = bg_1, mad_1
    else:
        bg, mad = bg_1, mad_1

    # Floor MAD using small fraction of local median (or global floor) to avoid division by zero on flat segments
    ch_floor = np.maximum(min_threshold_floor, 0.05 * np.maximum(bg, 0.0))
    mad_eff = np.maximum(mad * scale_factor, ch_floor)
    threshold = np.maximum(bg + float(sensitivity_lambda) * mad_eff, min_threshold_floor)
    return threshold, bg, mad_eff


def run_adaptive_detector(
    dataset: DASDataset,
    cfg: Optional[AdaptiveDetectorConfig] = None,
) -> DetectionResult:
    """Run Detector B: adaptive local-noise threshold detector."""
    if cfg is None:
        cfg = AdaptiveDetectorConfig()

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

    det_mask = frame_valid & (energy > threshold)
    z_excess = np.where(det_mask, (energy - bg_est) / np.maximum(mad_eff, 1e-12), 0.0)
    temporal_conf = np.clip((z_excess - cfg.sensitivity_lambda + 1.0) / 6.0, 0.0, 1.0)
    temporal_conf = np.where(det_mask, np.maximum(0.25, temporal_conf), 0.0)

    events = group_detections_to_events(
        det_mask=det_mask,
        energy=energy,
        frame_times_s=frame_times_s,
        detector_name="Adaptive Threshold",
        temporal_confidence=temporal_conf,
        spatial_support=None,
        min_duration_sec=cfg.min_duration_sec,
        merge_gap_sec=cfg.merge_gap_sec,
        max_channel_gap=cfg.max_channel_gap,
        min_channels_per_event=1,
        window_half_sec=0.5 * cfg.window_sec,
    )

    runtime_s = time.perf_counter() - t0
    return DetectionResult(
        detector_name="Adaptive Threshold",
        events=events,
        energy=energy,
        threshold=threshold,
        detection_mask=det_mask,
        frame_times_s=frame_times_s,
        runtime_s=runtime_s,
        temporal_confidence=temporal_conf,
        metadata={
            "background_median": bg_est,
            "mad_effective": mad_eff,
            "sensitivity_lambda": cfg.sensitivity_lambda,
        },
    )
