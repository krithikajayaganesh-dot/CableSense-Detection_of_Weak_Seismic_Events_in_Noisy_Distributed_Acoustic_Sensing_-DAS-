"""Tests for performance evaluation metrics, one-to-one matching, and page imports."""

from __future__ import annotations

import importlib
import pytest

from core.metrics import evaluate_detections
from core.models import DetectedEvent, GroundTruthEvent


def test_precision_recall_f1_and_one_to_one_matching() -> None:
    gt = [
        GroundTruthEvent("GT-1", onset_time_s=5.0, end_time_s=6.5, channel_start=10, channel_end=30),
        GroundTruthEvent("GT-2", onset_time_s=15.0, end_time_s=16.5, channel_start=20, channel_end=40),
    ]
    # Include a duplicate detection near GT-1 and a false positive at t=25s
    dets = [
        DetectedEvent("D-1", "Test", 5.1, 6.4, 12, 28, 20, 1.0, 0.9, 0.8, 0.85, 16),
        DetectedEvent("D-2", "Test", 5.25, 6.3, 14, 26, 20, 0.7, 0.8, 0.7, 0.75, 12),
        DetectedEvent("D-3", "Test", 25.0, 26.0, 5, 10, 7, 0.5, 0.6, 0.2, 0.4, 5),
    ]

    m = evaluate_detections(dets, gt, recording_duration_s=60.0, detector_name="Test", onset_tolerance_s=0.5)
    # Only 1 TP allowed for GT-1 despite duplicate D-2; D-2 and D-3 become FP; GT-2 is FN
    assert m.true_positives == 1
    assert m.false_positives == 2
    assert m.false_negatives == 1
    assert m.precision == pytest.approx(1.0 / 3.0)
    assert m.recall == pytest.approx(0.5)
    assert m.f1_score == pytest.approx(2.0 * (1 / 3) * 0.5 / ((1 / 3) + 0.5))
    assert m.false_alarms_per_min == pytest.approx(2.0)
    assert m.mean_abs_onset_error_s == pytest.approx(0.1)


def test_no_ground_truth_and_no_detections_edge_cases() -> None:
    dets = [DetectedEvent("D-1", "Test", 5.0, 6.0, 0, 5, 2, 1.0, 0.8, 0.5, 0.65, 5)]
    m_no_gt = evaluate_detections(dets, [], recording_duration_s=30.0)
    assert not m_no_gt.has_ground_truth
    assert m_no_gt.precision is None
    assert m_no_gt.f1_score is None

    gt = [GroundTruthEvent("GT-1", onset_time_s=5.0, end_time_s=6.0, channel_start=0, channel_end=10)]
    m_no_det = evaluate_detections([], gt, recording_duration_s=30.0)
    assert m_no_det.true_positives == 0
    assert m_no_det.false_negatives == 1
    assert m_no_det.precision == 0.0
    assert m_no_det.recall == 0.0
    assert m_no_det.f1_score == 0.0


def test_all_dashboard_pages_and_app_import_cleanly() -> None:
    modules = [
        "app",
        "pages.overview",
        "pages.data_explorer",
        "pages.signal_processing",
        "pages.event_detection",
        "pages.noise_lab",
        "pages.evaluation",
        "pages.experiments",
        "pages.research_report",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_end_to_end_experiment_and_csv_export(tmp_path) -> None:
    from core.experiment_manager import export_experiments_to_csv, run_single_experiment
    from core.noise_simulator import DegradationConfig
    from core.synthetic_generator import SyntheticConfig, generate_synthetic_das

    ds = generate_synthetic_das(
        SyntheticConfig(num_channels=32, duration_s=12.0, num_weak_events=1, num_strong_events=1, num_impulsive_events=0, random_seed=7)
    )
    proc_ds, results, metrics, record = run_single_experiment(
        raw_dataset=ds,
        degradation_cfg=DegradationConfig(gaussian_sigma=0.3, random_seed=7),
        notes="integration test",
    )
    assert proc_ds.data_category == "DEGRADED"
    assert set(results.keys()) == {"Fixed Threshold", "Adaptive Threshold", "Adaptive + Spatial"}
    assert set(metrics.keys()) == {"Fixed Threshold", "Adaptive Threshold", "Adaptive + Spatial"}
    out_csv = export_experiments_to_csv([record], output_path=tmp_path / "exp.csv")
    assert out_csv.exists()
    assert out_csv.read_text(encoding="utf-8").count("\n") >= 4


def test_all_pages_expose_render_and_report_builds() -> None:
    from core.synthetic_generator import SyntheticConfig, generate_synthetic_das
    from pages.research_report import _build_markdown_report

    page_modules = [
        "pages.overview",
        "pages.data_explorer",
        "pages.signal_processing",
        "pages.event_detection",
        "pages.noise_lab",
        "pages.evaluation",
        "pages.experiments",
        "pages.research_report",
    ]
    for mod_name in page_modules:
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, "render", None)), f"{mod_name} missing callable render()"

    ds = generate_synthetic_das(SyntheticConfig(num_channels=16, duration_s=8.0, random_seed=3))
    md = _build_markdown_report(ds, {"detrend_method": "linear"}, {}, {}, None)
    assert "CableSense Experimental Research Report" in md
    assert "SYNTHETIC" in md
