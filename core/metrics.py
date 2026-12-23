"""Quantitative event-level performance evaluation with one-to-one matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from core.energy_detector import DetectionResult
from core.models import DetectedEvent, GroundTruthEvent


@dataclass
class EvaluationMetrics:
    """Quantitative metrics comparing detected events against ground-truth annotations."""

    detector_name: str
    has_ground_truth: bool
    num_ground_truth: int
    num_detected: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    false_alarms_per_min: Optional[float]
    detection_rate: Optional[float]
    mean_onset_error_s: Optional[float]
    mean_abs_onset_error_s: Optional[float]
    runtime_s: float
    channel_detection_fraction: float
    matched_pairs: List[Tuple[str, str, float]] = field(default_factory=list)
    note: str = ""

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "Detector": self.detector_name,
            "GT Events": self.num_ground_truth if self.has_ground_truth else "N/A",
            "Detected": self.num_detected,
            "TP": self.true_positives if self.has_ground_truth else "N/A",
            "FP": self.false_positives if self.has_ground_truth else "N/A",
            "FN": self.false_negatives if self.has_ground_truth else "N/A",
            "Precision": round(self.precision, 4) if self.precision is not None else None,
            "Recall": round(self.recall, 4) if self.recall is not None else None,
            "F1 Score": round(self.f1_score, 4) if self.f1_score is not None else None,
            "FA / min": (
                round(self.false_alarms_per_min, 3)
                if self.false_alarms_per_min is not None
                else None
            ),
            "Mean |Onset Err| (s)": (
                round(self.mean_abs_onset_error_s, 4)
                if self.mean_abs_onset_error_s is not None
                else None
            ),
            "Runtime (s)": round(self.runtime_s, 4),
        }


def _events_match(
    gt: GroundTruthEvent,
    det: DetectedEvent,
    onset_tolerance_s: float,
    require_spatial_overlap: bool,
) -> Optional[float]:
    """Return signed onset error (det - gt) if candidate matches ground truth, else None.

    A detection matches a ground-truth event if either:
    - |det.onset_time_s - gt.onset_time_s| <= onset_tolerance_s, OR
    - temporal intervals overlap AND onset is within max(onset_tolerance_s, 0.5 * gt.duration_s)
    AND (when require_spatial_overlap is True) channel ranges overlap or are within 5 channels.
    """
    if require_spatial_overlap:
        ch_overlap = not (
            det.channel_end < (gt.channel_start - 5)
            or det.channel_start > (gt.channel_end + 5)
        )
        if not ch_overlap:
            return None

    onset_diff = det.onset_time_s - gt.onset_time_s
    overlap = min(det.end_time_s, gt.end_time_s) - max(det.onset_time_s, gt.onset_time_s)
    if abs(onset_diff) <= onset_tolerance_s or (
        overlap > 0 and abs(onset_diff) <= max(onset_tolerance_s, 0.75 * gt.duration_s)
    ):
        return float(onset_diff)
    return None


def evaluate_detections(
    detected_events: List[DetectedEvent],
    ground_truth_events: List[GroundTruthEvent],
    recording_duration_s: float,
    detector_name: str = "Detector",
    runtime_s: float = 0.0,
    onset_tolerance_s: float = 0.5,
    require_spatial_overlap: bool = True,
    detection_mask: Optional[np.ndarray] = None,
) -> EvaluationMetrics:
    """Evaluate detected events using greedy minimum-error one-to-one matching.

    One ground-truth event can match at most one detected event, preventing
    duplicate detections from inflating true positives.
    """
    ch_det_frac = float(np.mean(np.any(detection_mask, axis=1))) if detection_mask is not None and detection_mask.size > 0 else 0.0

    if not ground_truth_events:
        return EvaluationMetrics(
            detector_name=detector_name,
            has_ground_truth=False,
            num_ground_truth=0,
            num_detected=len(detected_events),
            true_positives=0,
            false_positives=0,
            false_negatives=0,
            precision=None,
            recall=None,
            f1_score=None,
            false_alarms_per_min=None,
            detection_rate=None,
            mean_onset_error_s=None,
            mean_abs_onset_error_s=None,
            runtime_s=float(runtime_s),
            channel_detection_fraction=ch_det_frac,
            note="No ground-truth annotations available; supervised metrics cannot be computed.",
        )

    # Build all valid (gt_idx, det_idx, abs_err, signed_err) candidate matches and match greedily by smallest error
    candidates: List[Tuple[float, int, int, float]] = []
    for gi, gt in enumerate(ground_truth_events):
        for di, det in enumerate(detected_events):
            err = _events_match(gt, det, onset_tolerance_s, require_spatial_overlap)
            if err is not None:
                candidates.append((abs(err), gi, di, err))

    candidates.sort(key=lambda x: x[0])
    matched_gt: set[int] = set()
    matched_det: set[int] = set()
    matched_pairs: List[Tuple[str, str, float]] = []
    onset_errors: List[float] = []

    for _, gi, di, err in candidates:
        if gi not in matched_gt and di not in matched_det:
            matched_gt.add(gi)
            matched_det.add(di)
            matched_pairs.append(
                (ground_truth_events[gi].event_id, detected_events[di].event_id, err)
            )
            onset_errors.append(err)

    tp = len(matched_gt)
    fp = len(detected_events) - tp
    fn = len(ground_truth_events) - tp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    dur_min = max(recording_duration_s / 60.0, 1e-9)
    fa_per_min = float(fp / dur_min)
    det_rate = recall

    mean_err = float(np.mean(onset_errors)) if onset_errors else None
    mean_abs_err = float(np.mean(np.abs(onset_errors))) if onset_errors else None

    return EvaluationMetrics(
        detector_name=detector_name,
        has_ground_truth=True,
        num_ground_truth=len(ground_truth_events),
        num_detected=len(detected_events),
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        false_alarms_per_min=fa_per_min,
        detection_rate=det_rate,
        mean_onset_error_s=mean_err,
        mean_abs_onset_error_s=mean_abs_err,
        runtime_s=float(runtime_s),
        channel_detection_fraction=ch_det_frac,
        matched_pairs=matched_pairs,
    )


def evaluate_detector_suite(
    results_by_name: Dict[str, DetectionResult],
    ground_truth_events: List[GroundTruthEvent],
    recording_duration_s: float,
    onset_tolerance_s: float = 0.5,
    require_spatial_overlap: bool = True,
) -> Dict[str, EvaluationMetrics]:
    """Evaluate all detectors on identical inputs and ground truth."""
    metrics_map: Dict[str, EvaluationMetrics] = {}
    for name, res in results_by_name.items():
        metrics_map[name] = evaluate_detections(
            detected_events=res.events,
            ground_truth_events=ground_truth_events,
            recording_duration_s=recording_duration_s,
            detector_name=name,
            runtime_s=res.runtime_s,
            onset_tolerance_s=onset_tolerance_s,
            require_spatial_overlap=require_spatial_overlap,
            detection_mask=res.detection_mask,
        )
    return metrics_map
