"""Reproducible experiment orchestration, stress-test sweeps, and CSV/JSON export."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

import config
from core.adaptive_detector import AdaptiveDetectorConfig, run_adaptive_detector
from core.energy_detector import DetectionResult, FixedEnergyConfig, run_fixed_energy_detector
from core.filtering import filter_dataset, fk_filter_dataset
from core.metrics import EvaluationMetrics, evaluate_detector_suite
from core.models import DASDataset, ExperimentRecord
from core.noise_simulator import DegradationConfig, apply_degradation
from core.preprocessing import DetrendMethod, NormMethod, preprocess_dataset
from core.spatial_detector import SpatialDetectorConfig, run_spatial_detector
from core.wavelet_denoising import ThresholdMode, wavelet_denoise_dataset


def run_preprocessing_pipeline(
    dataset: DASDataset,
    detrend_method: DetrendMethod = "linear",
    norm_method: NormMethod = "none",
    apply_bandpass: bool = True,
    low_hz: float = config.DEFAULT_FILTER_LOW_HZ,
    high_hz: float = config.DEFAULT_FILTER_HIGH_HZ,
    filter_order: int = config.DEFAULT_FILTER_ORDER,
    apply_wavelet: bool = False,
    wavelet_name: str = config.DEFAULT_WAVELET_NAME,
    wavelet_level: int = config.DEFAULT_WAVELET_LEVEL,
    wavelet_mode: ThresholdMode = "soft",
    apply_fk_filter: bool = False,
    fk_min_velocity_mps: float = 250.0,
) -> DASDataset:
    """Execute configurable preprocessing chain without mutating input dataset."""
    proc = preprocess_dataset(dataset, detrend_method=detrend_method, norm_method=norm_method)
    if apply_bandpass:
        proc = filter_dataset(proc, low_hz=low_hz, high_hz=high_hz, order=filter_order)
    if apply_fk_filter:
        proc = fk_filter_dataset(proc, min_velocity_mps=fk_min_velocity_mps)
    if apply_wavelet:
        proc, _ = wavelet_denoise_dataset(
            proc,
            wavelet=wavelet_name,
            level=wavelet_level,
            threshold_mode=wavelet_mode,
        )
    return proc


def run_all_detectors(
    dataset: DASDataset,
    fixed_cfg: Optional[FixedEnergyConfig] = None,
    adaptive_cfg: Optional[AdaptiveDetectorConfig] = None,
    spatial_cfg: Optional[SpatialDetectorConfig] = None,
) -> Dict[str, DetectionResult]:
    """Run Detectors A, B, and C on the exact same input DASDataset."""
    return {
        "Fixed Threshold": run_fixed_energy_detector(dataset, fixed_cfg),
        "Adaptive Threshold": run_adaptive_detector(dataset, adaptive_cfg),
        "Adaptive + Spatial": run_spatial_detector(dataset, spatial_cfg),
    }


def run_single_experiment(
    raw_dataset: DASDataset,
    preprocessing_kwargs: Optional[Dict[str, Any]] = None,
    degradation_cfg: Optional[DegradationConfig] = None,
    fixed_cfg: Optional[FixedEnergyConfig] = None,
    adaptive_cfg: Optional[AdaptiveDetectorConfig] = None,
    spatial_cfg: Optional[SpatialDetectorConfig] = None,
    onset_tolerance_s: float = config.DEFAULT_ONSET_TOLERANCE_SEC,
    notes: str = "",
) -> tuple[DASDataset, Dict[str, DetectionResult], Dict[str, EvaluationMetrics], ExperimentRecord]:
    """Execute end-to-end experiment: optional degradation -> preprocessing -> all 3 detectors -> evaluation."""
    if degradation_cfg is not None:
        exp_ds, _ = apply_degradation(raw_dataset, degradation_cfg)
        noise_dict = asdict(degradation_cfg)
    else:
        exp_ds = raw_dataset
        noise_dict = {"applied": False}

    pp_kwargs = preprocessing_kwargs or {}
    proc_ds = run_preprocessing_pipeline(exp_ds, **pp_kwargs)
    results = run_all_detectors(proc_ds, fixed_cfg=fixed_cfg, adaptive_cfg=adaptive_cfg, spatial_cfg=spatial_cfg)
    metrics = evaluate_detector_suite(
        results_by_name=results,
        ground_truth_events=proc_ds.ground_truth_events,
        recording_duration_s=proc_ds.duration_s,
        onset_tolerance_s=onset_tolerance_s,
    )

    exp_id = f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    record = ExperimentRecord(
        experiment_id=exp_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        dataset_name=exp_ds.source_name,
        data_category=exp_ds.data_category,
        random_seed=(
            degradation_cfg.random_seed
            if degradation_cfg is not None
            else raw_dataset.metadata.get("random_seed")
        ),
        preprocessing_config=pp_kwargs,
        noise_config=noise_dict,
        detector_configs={
            "Fixed Threshold": asdict(fixed_cfg or FixedEnergyConfig()),
            "Adaptive Threshold": asdict(adaptive_cfg or AdaptiveDetectorConfig()),
            "Adaptive + Spatial": asdict(spatial_cfg or SpatialDetectorConfig()),
        },
        metrics_by_detector={k: v.to_summary_dict() for k, v in metrics.items()},
        notes=notes,
    )
    return proc_ds, results, metrics, record


def run_parameter_sweep(
    raw_dataset: DASDataset,
    sweep_param: str,
    values: List[float],
    base_degradation: Optional[DegradationConfig] = None,
    preprocessing_kwargs: Optional[Dict[str, Any]] = None,
    fixed_cfg: Optional[FixedEnergyConfig] = None,
    adaptive_cfg: Optional[AdaptiveDetectorConfig] = None,
    spatial_cfg: Optional[SpatialDetectorConfig] = None,
    onset_tolerance_s: float = config.DEFAULT_ONSET_TOLERANCE_SEC,
) -> pd.DataFrame:
    """Sweep a single DegradationConfig parameter (e.g. gaussian_sigma) across values and collect metrics."""
    rows: List[Dict[str, Any]] = []
    base = base_degradation or DegradationConfig()
    pp_kwargs = preprocessing_kwargs or {}

    for val in values:
        cfg_dict = asdict(base)
        if sweep_param not in cfg_dict:
            raise ValueError(f"Unknown DegradationConfig field '{sweep_param}'.")
        cfg_dict[sweep_param] = float(val)
        deg_cfg = DegradationConfig(**cfg_dict)

        exp_ds, _ = apply_degradation(raw_dataset, deg_cfg)
        proc_ds = run_preprocessing_pipeline(exp_ds, **pp_kwargs)
        results = run_all_detectors(proc_ds, fixed_cfg, adaptive_cfg, spatial_cfg)
        metrics = evaluate_detector_suite(
            results,
            proc_ds.ground_truth_events,
            proc_ds.duration_s,
            onset_tolerance_s=onset_tolerance_s,
        )
        for det_name, m in metrics.items():
            row = m.to_summary_dict()
            row["sweep_param"] = sweep_param
            row["sweep_value"] = float(val)
            rows.append(row)

    return pd.DataFrame(rows)


def export_experiments_to_csv(records: List[ExperimentRecord], output_path: Optional[Path] = None) -> Path:
    """Flatten saved ExperimentRecord list to CSV in exports/reports/."""
    rows: List[Dict[str, Any]] = []
    for rec in records:
        for det_name, m_dict in rec.metrics_by_detector.items():
            rows.append(
                {
                    "experiment_id": rec.experiment_id,
                    "timestamp": rec.timestamp,
                    "dataset_name": rec.dataset_name,
                    "data_category": rec.data_category,
                    "random_seed": rec.random_seed,
                    **m_dict,
                    "notes": rec.notes,
                }
            )
    df = pd.DataFrame(rows)
    if output_path is None:
        output_path = config.REPORTS_EXPORT_DIR / f"cablesense_experiments_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def export_experiment_json(record: ExperimentRecord, output_path: Optional[Path] = None) -> Path:
    """Save a full ExperimentRecord as JSON for reproducibility."""
    if output_path is None:
        output_path = config.REPORTS_EXPORT_DIR / f"{record.experiment_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(asdict(record), f, indent=2, default=str)
    return output_path
