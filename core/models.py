"""Structured data models for CableSense."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np

DataCategory = Literal["REAL", "SYNTHETIC", "DEGRADED"]


@dataclass
class GroundTruthEvent:
    """Represents a known seismic-like event annotation."""

    event_id: str
    onset_time_s: float
    end_time_s: float
    channel_start: int
    channel_end: int
    event_type: str = "seismic"
    amplitude: float = 1.0
    dominant_freq_hz: float = 10.0
    apparent_velocity_mps: Optional[float] = None
    notes: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_time_s - self.onset_time_s)

    @property
    def channel_count(self) -> int:
        return max(0, self.channel_end - self.channel_start + 1)


@dataclass
class DetectedEvent:
    """Unified event representation returned by all CableSense detectors."""

    event_id: str
    detector_name: str
    onset_time_s: float
    end_time_s: float
    channel_start: int
    channel_end: int
    peak_channel: int
    peak_energy: float
    temporal_confidence: float
    spatial_support: float
    combined_confidence: float
    num_supporting_channels: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_time_s - self.onset_time_s)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "detector_name": self.detector_name,
            "onset_time_s": round(self.onset_time_s, 4),
            "end_time_s": round(self.end_time_s, 4),
            "duration_s": round(self.duration_s, 4),
            "channel_start": int(self.channel_start),
            "channel_end": int(self.channel_end),
            "peak_channel": int(self.peak_channel),
            "peak_energy": float(self.peak_energy),
            "temporal_confidence": round(float(self.temporal_confidence), 4),
            "spatial_support": round(float(self.spatial_support), 4),
            "combined_confidence": round(float(self.combined_confidence), 4),
            "num_supporting_channels": int(self.num_supporting_channels),
        }


@dataclass
class ValidationReport:
    """Results of running data quality and metadata validation on a DASDataset."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    num_nan: int = 0
    num_inf: int = 0
    num_missing_mask: int = 0
    constant_channels: List[int] = field(default_factory=list)
    zero_channels: List[int] = field(default_factory=list)
    valid_sample_fraction: float = 1.0


@dataclass
class DASDataset:
    """Core immutable-by-convention container for 2D multichannel DAS recordings.

    Shape of `data` and `validity_mask`: (num_channels, num_samples).
    """

    data: np.ndarray
    sampling_rate_hz: float
    channel_spacing_m: Optional[float] = None
    channel_coordinates_m: Optional[np.ndarray] = None
    time_axis_s: Optional[np.ndarray] = None
    units: str = "unknown"
    source_name: str = "untitled"
    data_category: DataCategory = "REAL"
    validity_mask: Optional[np.ndarray] = None
    ground_truth_events: List[GroundTruthEvent] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    inferred_fields: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim == 2:
            n_ch, n_samp = self.data.shape
            if self.validity_mask is None:
                self.validity_mask = np.isfinite(self.data)
            else:
                self.validity_mask = np.asarray(self.validity_mask, dtype=bool)
                # Ensure non-finite samples are always marked invalid
                self.validity_mask = self.validity_mask & np.isfinite(self.data)

            if self.time_axis_s is None and self.sampling_rate_hz > 0:
                self.time_axis_s = np.arange(n_samp, dtype=np.float64) / float(
                    self.sampling_rate_hz
                )
            if self.channel_coordinates_m is None and self.channel_spacing_m is not None:
                self.channel_coordinates_m = (
                    np.arange(n_ch, dtype=np.float64) * float(self.channel_spacing_m)
                )

    @property
    def num_channels(self) -> int:
        return int(self.data.shape[0]) if self.data.ndim >= 1 else 0

    @property
    def num_samples(self) -> int:
        return int(self.data.shape[1]) if self.data.ndim >= 2 else 0

    @property
    def duration_s(self) -> float:
        if self.sampling_rate_hz <= 0 or self.num_samples == 0:
            return 0.0
        return float(self.num_samples) / float(self.sampling_rate_hz)

    @property
    def valid_data_filled(self) -> np.ndarray:
        """Return a copy where invalid entries are replaced with channel-wise median (for safe DSP).

        Original `self.data` and `self.validity_mask` remain untouched.
        """
        out = self.data.copy()
        if self.validity_mask is None:
            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        invalid = ~self.validity_mask
        if not np.any(invalid):
            return out
        for ch in range(self.num_channels):
            inv_ch = invalid[ch]
            if np.any(inv_ch):
                valid_vals = out[ch, ~inv_ch]
                fill_val = float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0
                out[ch, inv_ch] = fill_val
        return out

    def copy_with(self, **kwargs: Any) -> "DASDataset":
        """Create a new DASDataset copying fields while overriding specified attributes."""
        params: Dict[str, Any] = {
            "data": self.data.copy(),
            "sampling_rate_hz": self.sampling_rate_hz,
            "channel_spacing_m": self.channel_spacing_m,
            "channel_coordinates_m": (
                self.channel_coordinates_m.copy()
                if self.channel_coordinates_m is not None
                else None
            ),
            "time_axis_s": self.time_axis_s.copy() if self.time_axis_s is not None else None,
            "units": self.units,
            "source_name": self.source_name,
            "data_category": self.data_category,
            "validity_mask": (
                self.validity_mask.copy() if self.validity_mask is not None else None
            ),
            "ground_truth_events": list(self.ground_truth_events),
            "metadata": dict(self.metadata),
            "inferred_fields": list(self.inferred_fields),
        }
        params.update(kwargs)
        return DASDataset(**params)


@dataclass
class ExperimentRecord:
    """Serializable record of a reproducible CableSense experiment run."""

    experiment_id: str
    timestamp: str
    dataset_name: str
    data_category: str
    random_seed: Optional[int]
    preprocessing_config: Dict[str, Any]
    noise_config: Dict[str, Any]
    detector_configs: Dict[str, Dict[str, Any]]
    metrics_by_detector: Dict[str, Dict[str, Any]]
    notes: str = ""
