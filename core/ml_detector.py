"""Detector D: DSP-Feature-Driven Machine Learning Classifier.

Extracts physically interpretable DSP features (local energy ratio, robust MAD
z-score, seismic-band spectral ratio, spectral flatness, spatial neighborhood
support, and lag-tolerant cross-channel coherence) per (channel, frame) and
trains a lightweight scikit-learn classifier while keeping DSP at the core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

import config
from core.adaptive_detector import compute_adaptive_threshold
from core.energy_detector import DetectionResult
from core.event_postprocessing import group_detections_to_events
from core.feature_extraction import compute_short_time_energy
from core.models import DASDataset
from core.spatial_detector import _compute_local_xcorr_coherence, compute_spatial_support

DSP_FEATURE_NAMES: List[str] = [
    "energy_bg_ratio",
    "mad_zscore",
    "seismic_band_ratio",
    "spectral_flatness",
    "spatial_support",
    "local_xcorr",
]


@dataclass
class DSPClassifierConfig:
    """Configuration for DSP-feature extraction and lightweight ML classification."""

    window_sec: float = config.DEFAULT_WINDOW_SEC
    hop_sec: float = config.DEFAULT_HOP_SEC
    background_window_sec: float = config.DEFAULT_ADAPTIVE_BG_WINDOW_SEC
    spatial_radius: int = config.DEFAULT_SPATIAL_RADIUS
    moveout_lag_sec: float = 0.25
    seismic_band_hz: Tuple[float, float] = (1.0, 15.0)
    model_type: str = "random_forest"  # "random_forest" or "logistic"
    n_estimators: int = 100
    max_depth: int = 8
    min_samples_leaf: int = 4
    prob_threshold: float = 0.58
    min_spatial_support: float = 0.25
    spatial_fusion_weight: float = 0.35
    augment_snr: bool = True
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC
    merge_gap_sec: float = config.DEFAULT_MERGE_GAP_SEC
    max_channel_gap: int = 3
    min_supporting_channels: int = 3
    random_seed: int = config.DEFAULT_RANDOM_SEED


@dataclass
class TrainedDSPModel:
    """Container for trained classifier pipeline and DSP feature diagnostics."""

    pipeline: Any
    model_type: str
    feature_names: List[str]
    feature_importances: Dict[str, float]
    train_accuracy: float
    train_roc_auc: Optional[float] = None
    num_positive_frames: int = 0
    num_negative_frames: int = 0


class _PureNumpyLogisticPipeline:
    """Pure NumPy/SciPy standardized logistic classifier fallback when sklearn DLL init fails."""

    def __init__(self, reg_lambda: float = 1.0) -> None:
        self.reg_lambda = float(reg_lambda)
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PureNumpyLogisticPipeline":
        from scipy.optimize import minimize

        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.maximum(np.std(X, axis=0), 1e-8)
        Xs = (X - self.mean_) / self.scale_

        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        sample_w = np.where(y == 1, 0.5 * len(y) / n_pos, 0.5 * len(y) / n_neg)

        def _loss_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            logits = np.clip(Xs @ w + b, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            eps = 1e-12
            bce = -np.mean(sample_w * (y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps)))
            loss = float(bce + 0.5 * self.reg_lambda * np.sum(w * w) / len(y))
            diff = sample_w * (probs - y) / len(y)
            grad_w = Xs.T @ diff + (self.reg_lambda / len(y)) * w
            grad_b = float(np.sum(diff))
            return loss, np.append(grad_w, grad_b)

        res = minimize(_loss_grad, np.zeros(Xs.shape[1] + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.weights_ = res.x[:-1]
        self.bias_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.scale_
        logits = np.clip(Xs @ self.weights_ + self.bias_, -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


def _extract_spectral_frame_features(
    data: np.ndarray,
    validity_mask: np.ndarray,
    frame_times_s: np.ndarray,
    sampling_rate_hz: float,
    window_sec: float,
    seismic_band_hz: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-(channel, frame) seismic-band energy ratio and spectral flatness."""
    n_ch, n_samp = data.shape
    n_frames = frame_times_s.size
    band_ratio = np.zeros((n_ch, n_frames), dtype=np.float64)
    flatness = np.ones((n_ch, n_frames), dtype=np.float64)
    if n_frames == 0:
        return band_ratio, flatness

    win_len = max(16, int(round(window_sec * sampling_rate_hz)))
    half_win = win_len // 2
    hann = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sampling_rate_hz))
    f_lo, f_hi = seismic_band_hz
    seis_mask = (freqs >= f_lo) & (freqs <= f_hi)
    total_mask = freqs >= 0.5
    if not np.any(seis_mask):
        seis_mask = total_mask

    clean = np.where(validity_mask, data, 0.0)
    for f_idx, t_s in enumerate(frame_times_s):
        center = int(round(float(t_s) * sampling_rate_hz))
        s = max(0, center - half_win)
        e = s + win_len
        if e > n_samp:
            e = n_samp
            s = max(0, e - win_len)
        seg = clean[:, s:e]
        if seg.shape[1] < win_len:
            pad_w = win_len - seg.shape[1]
            seg = np.pad(seg, ((0, 0), (0, pad_w)), mode="constant")
        seg = seg - np.mean(seg, axis=1, keepdims=True)
        pwr = np.abs(np.fft.rfft(seg * hann, axis=1)) ** 2 + 1e-18

        seis_p = np.sum(pwr[:, seis_mask], axis=1)
        tot_p = np.maximum(np.sum(pwr[:, total_mask], axis=1), 1e-18)
        band_ratio[:, f_idx] = np.clip(seis_p / tot_p, 0.0, 1.0)

        p_sub = pwr[:, total_mask]
        geo_mean = np.exp(np.mean(np.log(p_sub), axis=1))
        arith_mean = np.maximum(np.mean(p_sub, axis=1), 1e-18)
        flatness[:, f_idx] = np.clip(geo_mean / arith_mean, 0.0, 1.0)

    return band_ratio, flatness


def extract_dsp_feature_cube(
    dataset: DASDataset,
    cfg: Optional[DSPClassifierConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 6-channel DSP feature tensor (n_ch, n_frames, 6) and auxiliary maps.

    Returns:
        features: (n_ch, n_frames, 6)
        energy: (n_ch, n_frames)
        threshold_ref: (n_ch, n_frames)
        frame_times_s: (n_frames,)
        frame_valid: (n_ch, n_frames)
        spatial_support: (n_ch, n_frames)
    """
    if cfg is None:
        cfg = DSPClassifierConfig()

    energy, frame_times_s, frame_valid = compute_short_time_energy(
        dataset.data,
        sampling_rate_hz=dataset.sampling_rate_hz,
        window_sec=cfg.window_sec,
        hop_sec=cfg.hop_sec,
        validity_mask=dataset.validity_mask,
    )
    frame_dt_s = float(np.median(np.diff(frame_times_s))) if frame_times_s.size > 1 else cfg.hop_sec

    threshold_ref, bg_est, mad_eff = compute_adaptive_threshold(
        energy=energy,
        frame_valid=frame_valid,
        frame_dt_s=frame_dt_s,
        background_window_sec=cfg.background_window_sec,
        sensitivity_lambda=3.8,
        use_mad_scale_correction=True,
        censor_event_frames=True,
    )

    energy_bg_ratio = energy / np.maximum(bg_est, 1e-8)
    mad_zscore = (energy - bg_est) / np.maximum(mad_eff, 1e-8)

    band_ratio, flatness = _extract_spectral_frame_features(
        dataset.data,
        dataset.validity_mask,
        frame_times_s,
        dataset.sampling_rate_hz,
        cfg.window_sec,
        cfg.seismic_band_hz,
    )

    temporal_score = np.clip((mad_zscore - 2.0) / 5.0, 0.0, 1.0)
    temporal_score = np.where(frame_valid, temporal_score, 0.0)
    lag_frames = max(0, int(round(cfg.moveout_lag_sec / max(frame_dt_s, 1e-9))))
    spatial_support = compute_spatial_support(
        temporal_score=temporal_score,
        frame_valid=frame_valid,
        spatial_radius=cfg.spatial_radius,
        lag_frames=lag_frames,
    )

    local_xcorr = _compute_local_xcorr_coherence(
        dataset.data,
        dataset.validity_mask,
        frame_times_s,
        dataset.sampling_rate_hz,
        cfg.window_sec,
    )

    features = np.stack(
        [
            np.clip(energy_bg_ratio, 0.0, 50.0),
            np.clip(mad_zscore, -5.0, 30.0),
            band_ratio,
            flatness,
            spatial_support,
            local_xcorr,
        ],
        axis=-1,
    )
    return features, energy, threshold_ref, frame_times_s, frame_valid, spatial_support


def _build_frame_labels(
    dataset: DASDataset,
    frame_times_s: np.ndarray,
) -> np.ndarray:
    """Create binary ground-truth mask (n_ch, n_frames) from GroundTruthEvent list."""
    y = np.zeros((dataset.num_channels, frame_times_s.size), dtype=np.int32)
    for gt in dataset.ground_truth_events:
        ch_s = max(0, int(gt.channel_start))
        ch_e = min(dataset.num_channels - 1, int(gt.channel_end))
        t_mask = (frame_times_s >= gt.onset_time_s) & (frame_times_s <= gt.end_time_s)
        if ch_e >= ch_s and np.any(t_mask):
            y[ch_s : ch_e + 1, t_mask] = 1
    return y


def train_dsp_classifier(
    datasets: Sequence[DASDataset],
    cfg: Optional[DSPClassifierConfig] = None,
) -> TrainedDSPModel:
    """Train a lightweight scikit-learn classifier on extracted DSP features.

    When `cfg.augment_snr` is True, generates a controlled noisy copy of each
    labeled dataset so the classifier adapts across varying SNR regimes.
    """
    if cfg is None:
        cfg = DSPClassifierConfig()
    if not datasets:
        raise ValueError("At least one labeled DASDataset is required for training.")

    from core.noise_simulator import DegradationConfig, apply_degradation

    expanded_datasets: List[DASDataset] = []
    for idx, ds in enumerate(datasets):
        if not ds.ground_truth_events:
            continue
        expanded_datasets.append(ds)
        if cfg.augment_snr:
            deg_ds, _ = apply_degradation(
                ds,
                DegradationConfig(
                    gaussian_sigma=0.45,
                    corrupted_channel_fraction=0.05,
                    random_seed=cfg.random_seed + idx,
                ),
            )
            expanded_datasets.append(deg_ds)

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    for ds in expanded_datasets:
        feats, _, _, f_times, f_valid, _ = extract_dsp_feature_cube(ds, cfg)
        labels = _build_frame_labels(ds, f_times)
        valid_flat = f_valid.ravel()
        X_parts.append(feats.reshape(-1, len(DSP_FEATURE_NAMES))[valid_flat])
        y_parts.append(labels.ravel()[valid_flat])

    if not X_parts:
        raise ValueError("Training datasets contain no ground_truth_events.")

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training labels must contain both event (1) and background (0) frames.")

    used_model_type = cfg.model_type
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        if cfg.model_type == "logistic":
            clf = LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                random_state=cfg.random_seed,
            )
        else:
            clf = RandomForestClassifier(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                min_samples_leaf=cfg.min_samples_leaf,
                class_weight="balanced_subsample",
                random_state=cfg.random_seed,
                n_jobs=1,
            )

        pipe: Any = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X, y)
        preds = pipe.predict(X)
        probs = pipe.predict_proba(X)[:, 1]
        acc = float(np.mean(preds == y))
        auc = float(roc_auc_score(y, probs))
        if hasattr(clf, "feature_importances_"):
            raw_imp = clf.feature_importances_
        else:
            raw_imp = np.abs(clf.coef_[0])
            raw_imp = raw_imp / max(float(np.sum(raw_imp)), 1e-12)
    except (ImportError, OSError):
        used_model_type = "scipy_logistic_fallback"
        pipe = _PureNumpyLogisticPipeline().fit(X, y)
        preds = pipe.predict(X)
        probs = pipe.predict_proba(X)[:, 1]
        acc = float(np.mean(preds == y))
        # Exact Mann-Whitney U ROC-AUC without sklearn
        pos_p = probs[y == 1][:, None]
        neg_p = probs[y == 0][None, :]
        auc = float(np.mean((pos_p > neg_p) + 0.5 * (pos_p == neg_p)))
        raw_imp = np.abs(pipe.weights_)
        raw_imp = raw_imp / max(float(np.sum(raw_imp)), 1e-12)

    importances = {
        name: round(float(val), 4)
        for name, val in zip(DSP_FEATURE_NAMES, raw_imp)
    }

    return TrainedDSPModel(
        pipeline=pipe,
        model_type=used_model_type,
        feature_names=list(DSP_FEATURE_NAMES),
        feature_importances=importances,
        train_accuracy=acc,
        train_roc_auc=auc,
        num_positive_frames=n_pos,
        num_negative_frames=n_neg,
    )


def run_ml_detector(
    dataset: DASDataset,
    trained_model: TrainedDSPModel,
    cfg: Optional[DSPClassifierConfig] = None,
) -> DetectionResult:
    """Run Detector D: DSP-feature-driven ML classifier with spatial post-processing."""
    if cfg is None:
        cfg = DSPClassifierConfig()

    t0 = time.perf_counter()
    feats, energy, threshold_ref, frame_times_s, frame_valid, spatial_support = (
        extract_dsp_feature_cube(dataset, cfg)
    )
    n_ch, n_frames, n_feat = feats.shape
    prob_map = np.zeros((n_ch, n_frames), dtype=np.float64)

    valid_flat = frame_valid.ravel()
    if np.any(valid_flat):
        X_flat = feats.reshape(-1, n_feat)[valid_flat]
        probs_valid = trained_model.pipeline.predict_proba(X_flat)[:, 1]
        prob_flat = np.zeros(valid_flat.size, dtype=np.float64)
        prob_flat[valid_flat] = probs_valid
        prob_map = prob_flat.reshape(n_ch, n_frames)

    # Adaptive spatial-coherence probability fusion suppresses isolated single-channel spikes
    w_sp = float(np.clip(cfg.spatial_fusion_weight, 0.0, 1.0))
    fused_score = (1.0 - w_sp) * prob_map + w_sp * spatial_support
    det_mask = (
        frame_valid
        & (fused_score >= float(cfg.prob_threshold))
        & (spatial_support >= float(cfg.min_spatial_support))
    )
    events = group_detections_to_events(
        det_mask=det_mask,
        energy=energy,
        frame_times_s=frame_times_s,
        detector_name="DSP-ML Classifier",
        temporal_confidence=prob_map,
        spatial_support=spatial_support,
        min_duration_sec=cfg.min_duration_sec,
        merge_gap_sec=cfg.merge_gap_sec,
        max_channel_gap=cfg.max_channel_gap,
        min_channels_per_event=max(1, int(cfg.min_supporting_channels)),
        window_half_sec=0.5 * cfg.window_sec,
    )

    runtime_s = time.perf_counter() - t0
    return DetectionResult(
        detector_name="DSP-ML Classifier",
        events=events,
        energy=energy,
        threshold=threshold_ref,
        detection_mask=det_mask,
        frame_times_s=frame_times_s,
        runtime_s=runtime_s,
        temporal_confidence=prob_map,
        spatial_support=spatial_support,
        metadata={
            "model_type": trained_model.model_type,
            "prob_threshold": float(cfg.prob_threshold),
            "feature_importances": trained_model.feature_importances,
        },
    )
