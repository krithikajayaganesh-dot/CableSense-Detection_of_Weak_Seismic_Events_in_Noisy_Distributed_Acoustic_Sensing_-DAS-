"""Detector A: Conventional fixed-threshold short-time energy detector."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import List, Optional
import numpy as np

import config
from core.event_postprocessing import group_detections_to_events
from core.feature_extraction import compute_short_time_energy
from core.models import DASDataset, DetectedEvent


@dataclass
class FixedEnergyConfig:
    """Parameters for conventional fixed-threshold short-time energy detection."""

    window_sec: float = config.DEFAULT_WINDOW_SEC
    hop_sec: float = config.DEFAULT_HOP_SEC
    threshold_multiplier: float = config.DEFAULT_FIXED_THRESHOLD_MULT
    threshold_mode: str = "global_median_mad"  # "global_median_mad" or "global_mean_std" or "absolute"
    absolute_threshold: Optional[float] = None
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC
    merge_gap_sec: float = config.DEFAULT_MERGE_GAP_SEC
    max_channel_gap: int = 3


@dataclass
class DetectionResult:
    """Full output of a detector run including matrices for visualization."""

    detector_name: str
    events: List[DetectedEvent]
    energy: np.ndarray
    threshold: np.ndarray
    detection_mask: np.ndarray
    frame_times_s: np.ndarray
    runtime_s: float
    temporal_confidence: Optional[np.ndarray] = None
    spatial_support: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)


def run_fixed_energy_detector(
    dataset: DASDataset,
    cfg: Optional[FixedEnergyConfig] = None,
) -> DetectionResult:
    """Run Detector A: fixed global threshold applied to short-time energy E[c, n]."""
    if cfg is None:
        cfg = FixedEnergyConfig()

    t0 = time.perf_counter()
    energy, frame_times_s, frame_valid = compute_short_time_energy(
        dataset.data,
        sampling_rate_hz=dataset.sampling_rate_hz,
        window_sec=cfg.window_sec,
        hop_sec=cfg.hop_sec,
        validity_mask=dataset.validity_mask,
    )

    valid_energies = energy[frame_valid]
    if valid_energies.size == 0:
        thr_val = 1.0
    elif cfg.threshold_mode == "absolute" and cfg.absolute_threshold is not None:
        thr_val = float(cfg.absolute_threshold)
    elif cfg.threshold_mode == "global_mean_std":
        mu = float(np.mean(valid_energies))
        sd = float(np.std(valid_energies))
        thr_val = mu + cfg.threshold_multiplier * max(sd, 1e-12)
    else:
        med = float(np.median(valid_energies))
        mad = float(np.median(np.abs(valid_energies - med)))
        sigma_e = 1.4826 * mad
        if sigma_e <= 1e-12:
            sigma_e = max(float(np.std(valid_energies)), 1e-12)
        thr_val = med + cfg.threshold_multiplier * sigma_e

    thr_val = max(thr_val, 1e-12)
    threshold_mat = np.full_like(energy, thr_val, dtype=np.float64)
    det_mask = frame_valid & (energy > threshold_mat)

    # Relative temporal confidence via normalized excess ratio
    ratio = np.where(det_mask, (energy - threshold_mat) / np.maximum(threshold_mat, 1e-12), 0.0)
    temporal_conf = np.clip(ratio / (1.0 + ratio), 0.0, 1.0)

    events = group_detections_to_events(
        det_mask=det_mask,
        energy=energy,
        frame_times_s=frame_times_s,
        detector_name="Fixed Threshold",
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
        detector_name="Fixed Threshold",
        events=events,
        energy=energy,
        threshold=threshold_mat,
        detection_mask=det_mask,
        frame_times_s=frame_times_s,
        runtime_s=runtime_s,
        temporal_confidence=temporal_conf,
        metadata={"threshold_value": thr_val, "threshold_mode": cfg.threshold_mode},
    )
