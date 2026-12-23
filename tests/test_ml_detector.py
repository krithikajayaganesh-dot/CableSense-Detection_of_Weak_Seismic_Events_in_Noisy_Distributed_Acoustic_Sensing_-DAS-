"""Tests for DSP-feature-driven ML classifier (Detector D)."""

from __future__ import annotations

import numpy as np

from core.ml_detector import (
    DSP_FEATURE_NAMES,
    DSPClassifierConfig,
    extract_dsp_feature_cube,
    run_ml_detector,
    train_dsp_classifier,
)
from core.synthetic_generator import SyntheticConfig, generate_synthetic_das


def test_dsp_feature_extraction_and_ml_training() -> None:
    train_ds = generate_synthetic_das(
        SyntheticConfig(
            num_channels=32,
            duration_s=15.0,
            num_weak_events=1,
            num_strong_events=1,
            num_impulsive_events=0,
            random_seed=11,
        )
    )
    cfg = DSPClassifierConfig(model_type="random_forest", n_estimators=25, max_depth=4)
    feats, energy, _, f_times, f_valid, _ = extract_dsp_feature_cube(train_ds, cfg)
    assert feats.shape == (32, f_times.size, len(DSP_FEATURE_NAMES))
    assert np.all(np.isfinite(feats))

    model = train_dsp_classifier([train_ds], cfg)
    assert set(model.feature_importances.keys()) == set(DSP_FEATURE_NAMES)
    assert model.train_roc_auc is not None and model.train_roc_auc > 0.75

    test_ds = generate_synthetic_das(
        SyntheticConfig(
            num_channels=32,
            duration_s=15.0,
            num_weak_events=1,
            num_strong_events=1,
            num_impulsive_events=0,
            random_seed=22,
        )
    )
    res = run_ml_detector(test_ds, model, cfg)
    assert res.detector_name == "DSP-ML Classifier"
    assert res.temporal_confidence is not None
    assert len(res.events) >= 1
