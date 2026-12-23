"""Common event post-processing and cross-channel grouping for all detectors."""

from __future__ import annotations

from typing import List, Optional
import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, label

from core.models import DetectedEvent


def _clean_temporal_detections(
    det_mask: np.ndarray,
    frame_dt_s: float,
    min_duration_sec: float,
    merge_gap_sec: float,
) -> np.ndarray:
    """Per-channel temporal gap merging and short-burst removal."""
    n_ch, n_frames = det_mask.shape
    if n_frames == 0:
        return det_mask.copy()

    out = det_mask.copy()
    gap_frames = max(0, int(round(merge_gap_sec / max(frame_dt_s, 1e-9))))
    min_frames = max(1, int(np.ceil(min_duration_sec / max(frame_dt_s, 1e-9))))

    if gap_frames > 0:
        struct = np.ones((1, 2 * gap_frames + 1), dtype=bool)
        # Close short gaps within each channel independently
        out = binary_closing(out, structure=struct)

    if min_frames > 1:
        for ch in range(n_ch):
            row = out[ch]
            if not np.any(row):
                continue
            # Find contiguous True runs
            padded = np.concatenate(([False], row, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1)
            for s, e in zip(starts, ends):
                if (e - s) < min_frames:
                    out[ch, s:e] = False

    return out


def group_detections_to_events(
    det_mask: np.ndarray,
    energy: np.ndarray,
    frame_times_s: np.ndarray,
    detector_name: str,
    temporal_confidence: Optional[np.ndarray] = None,
    spatial_support: Optional[np.ndarray] = None,
    min_duration_sec: float = 0.25,
    merge_gap_sec: float = 0.30,
    max_channel_gap: int = 3,
    min_channels_per_event: int = 1,
    window_half_sec: float = 0.2,
) -> List[DetectedEvent]:
    """Group frame-level channel detections into unified, non-duplicate DetectedEvent objects.

    Ensures a single propagating seismic event across many channels is counted once
    rather than once per channel, while bridging small dead-channel gaps.
    """
    det = np.asarray(det_mask, dtype=bool)
    if det.ndim != 2 or det.size == 0 or not np.any(det):
        return []

    n_ch, n_frames = det.shape
    frame_dt_s = (
        float(np.median(np.diff(frame_times_s))) if frame_times_s.size > 1 else 0.05
    )

    cleaned = _clean_temporal_detections(
        det,
        frame_dt_s=frame_dt_s,
        min_duration_sec=min_duration_sec,
        merge_gap_sec=merge_gap_sec,
    )
    if not np.any(cleaned):
        return []

    # Bridge small channel gaps (e.g., corrupted/dead channels) and time moveout
    ch_dil = max(0, int(max_channel_gap))
    t_dil = max(0, int(round(merge_gap_sec / max(frame_dt_s, 1e-9))))
    if ch_dil > 0 or t_dil > 0:
        footprint = np.ones((2 * ch_dil + 1, 2 * t_dil + 1), dtype=bool)
        bridged = binary_dilation(cleaned, structure=footprint)
    else:
        bridged = cleaned

    # 8-connectivity grouping on bridged support, then map back to actual cleaned detections
    labels, num_features = label(bridged, structure=np.ones((3, 3), dtype=int))
    if num_features == 0:
        return []

    if temporal_confidence is None:
        temporal_confidence = np.where(cleaned, 1.0, 0.0)
    if spatial_support is None:
        spatial_support = np.where(cleaned, 1.0, 0.0)

    events: List[DetectedEvent] = []
    event_idx = 1

    for comp_id in range(1, num_features + 1):
        # Only inspect actual triggered pixels inside this connected component
        active_mask = cleaned & (labels == comp_id)
        ch_idx, fr_idx = np.nonzero(active_mask)
        if ch_idx.size == 0:
            continue

        unique_channels = np.unique(ch_idx)
        if unique_channels.size < min_channels_per_event:
            continue

        t_start = max(0.0, float(frame_times_s[np.min(fr_idx)] - window_half_sec))
        t_end = float(frame_times_s[np.max(fr_idx)] + window_half_sec)
        if (t_end - t_start) < min_duration_sec:
            continue

        comp_energies = energy[ch_idx, fr_idx]
        max_pos = int(np.argmax(comp_energies))
        peak_energy = float(comp_energies[max_pos])
        peak_channel = int(ch_idx[max_pos])

        t_conf = float(np.mean(temporal_confidence[ch_idx, fr_idx]))
        s_supp = float(np.mean(spatial_support[ch_idx, fr_idx]))
        # Relative algorithmic confidence score in [0, 1]
        combined = float(np.clip(0.55 * t_conf + 0.45 * s_supp, 0.0, 1.0))

        events.append(
            DetectedEvent(
                event_id=f"{detector_name[:3].upper()}-{event_idx:03d}",
                detector_name=detector_name,
                onset_time_s=t_start,
                end_time_s=t_end,
                channel_start=int(np.min(unique_channels)),
                channel_end=int(np.max(unique_channels)),
                peak_channel=peak_channel,
                peak_energy=peak_energy,
                temporal_confidence=t_conf,
                spatial_support=s_supp,
                combined_confidence=combined,
                num_supporting_channels=int(unique_channels.size),
                metadata={
                    "active_channel_frames": int(ch_idx.size),
                },
            )
        )
        event_idx += 1

    events.sort(key=lambda e: e.onset_time_s)
    for i, ev in enumerate(events, start=1):
        ev.event_id = f"{detector_name[:3].upper()}-{i:03d}"
    return events
