"""Data loading utilities for CSV, NPY, NPZ, HDF5, and optional DASCore formats."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

import config
from core.models import DASDataset, GroundTruthEvent
from core.synthetic_generator import SyntheticConfig, generate_synthetic_das

try:
    import h5py

    HAS_H5PY = True
except ImportError:  # pragma: no cover
    h5py = None
    HAS_H5PY = False

try:
    import dascore as dc

    HAS_DASCORE = True
except ImportError:  # pragma: no cover
    dc = None
    HAS_DASCORE = False


def inspect_hdf5(source: Union[str, Path, bytes, io.BytesIO]) -> Dict[str, Any]:
    """Inspect an HDF5 file and list all datasets, shapes, dtypes, and attributes."""
    if not HAS_H5PY:
        raise ImportError("h5py is required to inspect HDF5 files.")

    file_obj = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    datasets: List[Dict[str, Any]] = []
    root_attrs: Dict[str, Any] = {}

    with h5py.File(file_obj, "r") as f:
        root_attrs = {k: _to_python_scalar(v) for k, v in f.attrs.items()}

        def _visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                attrs = {k: _to_python_scalar(v) for k, v in obj.attrs.items()}
                datasets.append(
                    {
                        "path": name,
                        "shape": tuple(int(s) for s in obj.shape),
                        "ndim": int(obj.ndim),
                        "dtype": str(obj.dtype),
                        "attrs": attrs,
                    }
                )

        f.visititems(_visitor)

    return {"root_attrs": root_attrs, "datasets": datasets}


def _to_python_scalar(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        if val.size == 1:
            return val.item()
        return val.tolist()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def _extract_rate_and_spacing_from_attrs(
    attrs: Dict[str, Any],
) -> Tuple[Optional[float], Optional[float], Optional[str], List[str]]:
    """Inspect HDF5 attribute keys for sampling rate, dt, channel spacing, and units."""
    inferred: List[str] = []
    fs: Optional[float] = None
    dx: Optional[float] = None
    units: Optional[str] = None

    lower_map = {k.lower(): (k, v) for k, v in attrs.items()}

    for key in ("sampling_rate", "sampling_rate_hz", "fs", "sample_rate", "rate_hz"):
        if key in lower_map:
            try:
                val = float(lower_map[key][1])
                if val > 0:
                    fs = val
                    break
            except (TypeError, ValueError):
                pass

    if fs is None:
        for key in ("dt", "delta_t", "time_step", "dt_s"):
            if key in lower_map:
                try:
                    dt = float(lower_map[key][1])
                    if dt > 0:
                        fs = 1.0 / dt
                        inferred.append(f"sampling_rate_hz (computed from {lower_map[key][0]}={dt})")
                        break
                except (TypeError, ValueError):
                    pass

    for key in ("dx", "dx_m", "channel_spacing", "channel_spacing_m", "gauge_length", "spatial_sampling"):
        if key in lower_map:
            try:
                val = float(lower_map[key][1])
                if val > 0:
                    dx = val
                    break
            except (TypeError, ValueError):
                pass

    for key in ("units", "unit", "data_units"):
        if key in lower_map and isinstance(lower_map[key][1], str):
            units = lower_map[key][1]
            break

    return fs, dx, units, inferred


def load_csv(
    source: Union[str, Path, bytes, io.BytesIO],
    sampling_rate_hz: Optional[float] = None,
    channel_spacing_m: Optional[float] = None,
    transpose: bool = False,
    source_name: str = "uploaded.csv",
) -> DASDataset:
    """Load a 2D numeric CSV into a DASDataset.

    By default rows represent channels and columns represent time samples
    unless `transpose=True` (e.g. columns are channels).
    """
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    # Detect whether the first line is a header or numeric data so headerless CSV matrices don't lose row 0
    if isinstance(buf, io.BytesIO):
        raw_bytes = buf.getvalue()
        first_line = raw_bytes.splitlines()[0].decode("utf-8", errors="replace") if raw_bytes else ""
        buf = io.BytesIO(raw_bytes)
    else:
        with open(buf, "r", encoding="utf-8", errors="replace") as f:
            first_line = f.readline()

    tokens = [tok.strip() for tok in first_line.strip().split(",") if tok.strip() != ""]
    first_row_all_numeric = False
    if tokens:
        try:
            [float(tok) for tok in tokens]
            first_row_all_numeric = True
        except ValueError:
            first_row_all_numeric = False

    df = pd.read_csv(buf, header=None if first_row_all_numeric else 0)
    if df.empty:
        raise ValueError("CSV file is empty.")

    # Drop non-numeric columns (e.g., timestamp strings) while notifying via metadata
    numeric_df = df.select_dtypes(include=[np.number])
    dropped_cols = [c for c in df.columns if c not in numeric_df.columns]
    if numeric_df.empty:
        raise ValueError("CSV contains no numeric signal columns.")

    # Detect if first numeric column is a monotonic time vector when transpose=True
    time_axis: Optional[np.ndarray] = None
    inferred: List[str] = []
    if transpose and numeric_df.shape[1] >= 2:
        first_col_name = str(numeric_df.columns[0]).lower()
        first_col = numeric_df.iloc[:, 0].to_numpy(dtype=np.float64)
        if ("time" in first_col_name or first_col_name == "t") and np.all(np.diff(first_col) > 0):
            time_axis = first_col
            if sampling_rate_hz is None:
                dt = float(np.median(np.diff(first_col)))
                if dt > 0:
                    sampling_rate_hz = 1.0 / dt
                    inferred.append("sampling_rate_hz (inferred from CSV time column)")
            numeric_df = numeric_df.iloc[:, 1:]

    arr = numeric_df.to_numpy(dtype=np.float64)
    if transpose:
        arr = arr.T

    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected 2D numeric matrix from CSV, got shape {arr.shape}.")

    if sampling_rate_hz is None or sampling_rate_hz <= 0:
        raise ValueError(
            "Sampling rate (Hz) is required for CSV files without a valid monotonic time column."
        )

    return DASDataset(
        data=arr,
        sampling_rate_hz=float(sampling_rate_hz),
        channel_spacing_m=channel_spacing_m,
        time_axis_s=time_axis,
        units="unknown",
        source_name=source_name,
        data_category="REAL",
        metadata={"dropped_non_numeric_columns": dropped_cols},
        inferred_fields=inferred,
    )


def load_npy(
    source: Union[str, Path, bytes, io.BytesIO],
    sampling_rate_hz: Optional[float] = None,
    channel_spacing_m: Optional[float] = None,
    transpose: bool = False,
    source_name: str = "uploaded.npy",
) -> DASDataset:
    """Load a 2D NumPy .npy file into a DASDataset."""
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    arr = np.load(buf, allow_pickle=False)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("NPY array is empty.")
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array in NPY file, got {arr.ndim}D shape {arr.shape}.")
    if transpose:
        arr = arr.T

    if sampling_rate_hz is None or sampling_rate_hz <= 0:
        raise ValueError("Sampling rate (Hz) must be provided (> 0) when loading raw .npy arrays.")

    return DASDataset(
        data=arr,
        sampling_rate_hz=float(sampling_rate_hz),
        channel_spacing_m=channel_spacing_m,
        units="unknown",
        source_name=source_name,
        data_category="REAL",
    )


def load_npz(
    source: Union[str, Path, bytes, io.BytesIO],
    sampling_rate_hz: Optional[float] = None,
    channel_spacing_m: Optional[float] = None,
    array_key: Optional[str] = None,
    transpose: bool = False,
    source_name: str = "uploaded.npz",
) -> DASDataset:
    """Load a .npz archive containing a 2D signal array and optional metadata."""
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with np.load(buf, allow_pickle=False) as npz:
        keys = list(npz.files)
        if not keys:
            raise ValueError("NPZ archive contains no arrays.")

        if array_key is not None:
            if array_key not in keys:
                raise ValueError(f"Requested key '{array_key}' not found in NPZ keys: {keys}.")
            chosen_key = array_key
        elif "data" in keys:
            chosen_key = "data"
        else:
            two_d_keys = [k for k in keys if np.asarray(npz[k]).ndim == 2 and npz[k].dtype != bool]
            if len(two_d_keys) == 1:
                chosen_key = two_d_keys[0]
            elif len(two_d_keys) == 0:
                raise ValueError(f"NPZ archive contains no 2D numeric signal arrays (keys: {keys}).")
            else:
                raise ValueError(
                    f"Ambiguous NPZ archive with multiple 2D arrays {two_d_keys}; specify array_key."
                )

        arr = np.asarray(npz[chosen_key], dtype=np.float64)
        if transpose:
            arr = arr.T

        inferred: List[str] = []
        fs = sampling_rate_hz
        if fs is None and "sampling_rate_hz" in keys:
            fs = float(np.asarray(npz["sampling_rate_hz"]).item())
        if fs is None or fs <= 0:
            raise ValueError("Sampling rate (Hz) is missing or invalid in NPZ archive.")

        dx = channel_spacing_m
        if dx is None and "channel_spacing_m" in keys:
            dx = float(np.asarray(npz["channel_spacing_m"]).item())

        mask = None
        if "validity_mask" in keys:
            m_arr = np.asarray(npz["validity_mask"], dtype=bool)
            if transpose and m_arr.ndim == 2:
                m_arr = m_arr.T
            if m_arr.shape == arr.shape:
                mask = m_arr

        category = "REAL"
        if "data_category" in keys:
            category_val = str(np.asarray(npz["data_category"]).item())
            if category_val in ("REAL", "SYNTHETIC", "DEGRADED"):
                category = category_val

        gt_events: List[GroundTruthEvent] = []
        if "gt_onsets" in keys and "gt_ends" in keys:
            onsets = np.asarray(npz["gt_onsets"], dtype=float)
            ends = np.asarray(npz["gt_ends"], dtype=float)
            ch_s = np.asarray(npz["gt_ch_start"], dtype=int) if "gt_ch_start" in keys else np.zeros(len(onsets), dtype=int)
            ch_e = np.asarray(npz["gt_ch_end"], dtype=int) if "gt_ch_end" in keys else np.full(len(onsets), arr.shape[0] - 1, dtype=int)
            for idx in range(len(onsets)):
                gt_events.append(
                    GroundTruthEvent(
                        event_id=f"GT-{idx + 1:02d}",
                        onset_time_s=float(onsets[idx]),
                        end_time_s=float(ends[idx]),
                        channel_start=int(ch_s[idx]),
                        channel_end=int(ch_e[idx]),
                    )
                )

    return DASDataset(
        data=arr,
        sampling_rate_hz=float(fs),
        channel_spacing_m=dx,
        source_name=source_name,
        data_category=category,  # type: ignore[arg-type]
        validity_mask=mask,
        ground_truth_events=gt_events,
        inferred_fields=inferred,
    )


def load_hdf5(
    source: Union[str, Path, bytes, io.BytesIO],
    dataset_path: Optional[str] = None,
    sampling_rate_hz: Optional[float] = None,
    channel_spacing_m: Optional[float] = None,
    transpose: bool = False,
    source_name: str = "uploaded.h5",
) -> DASDataset:
    """Load an HDF5 file with explicit dataset selection and attribute inspection."""
    if not HAS_H5PY:
        raise ImportError("h5py is required to load HDF5 files.")

    info = inspect_hdf5(source)
    two_d = [d for d in info["datasets"] if d["ndim"] == 2]
    if not info["datasets"]:
        raise ValueError("HDF5 file contains no datasets.")
    if not two_d and dataset_path is None:
        raise ValueError(
            "HDF5 file contains no 2D datasets. Available datasets: "
            + ", ".join(f"{d['path']} {d['shape']}" for d in info["datasets"])
        )

    if dataset_path is None:
        if len(two_d) == 1:
            dataset_path = two_d[0]["path"]
        else:
            candidates = ", ".join(f"{d['path']} {d['shape']}" for d in two_d)
            raise ValueError(
                f"Ambiguous HDF5 file: multiple 2D datasets found ({candidates}). "
                "Please select the signal dataset explicitly."
            )

    file_obj = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with h5py.File(file_obj, "r") as f:
        if dataset_path not in f:
            raise ValueError(f"Dataset '{dataset_path}' not found in HDF5 file.")
        ds = f[dataset_path]
        arr = np.asarray(ds[...], dtype=np.float64)
        ds_attrs = {k: _to_python_scalar(v) for k, v in ds.attrs.items()}
        root_attrs = {k: _to_python_scalar(v) for k, v in f.attrs.items()}

    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Selected HDF5 dataset '{dataset_path}' must be non-empty 2D, got {arr.shape}.")
    if transpose:
        arr = arr.T

    merged_attrs = {**root_attrs, **ds_attrs}
    attr_fs, attr_dx, attr_units, inferred = _extract_rate_and_spacing_from_attrs(merged_attrs)

    fs = sampling_rate_hz if sampling_rate_hz is not None else attr_fs
    if fs is None or fs <= 0:
        raise ValueError(
            "Sampling rate (Hz) not found in HDF5 attributes. Please provide sampling_rate_hz explicitly."
        )

    dx = channel_spacing_m if channel_spacing_m is not None else attr_dx
    if dx is None:
        inferred.append("channel_spacing_m (unknown / omitted)")

    return DASDataset(
        data=arr,
        sampling_rate_hz=float(fs),
        channel_spacing_m=dx,
        units=attr_units or "unknown",
        source_name=f"{source_name}:{dataset_path}",
        data_category="REAL",
        metadata={"hdf5_dataset_path": dataset_path, "hdf5_attrs": merged_attrs},
        inferred_fields=inferred,
    )


def load_with_dascore(
    file_path: Union[str, Path],
    source_name: Optional[str] = None,
) -> DASDataset:
    """Load DAS file formats supported by DASCore when installed."""
    if not HAS_DASCORE:
        raise ImportError(
            "DASCore is not installed. Use CSV, NPY, NPZ, or HDF5 loaders, "
            "or install dascore separately."
        )
    spool = dc.spool(str(file_path))
    if len(spool) == 0:
        raise ValueError(f"DASCore found no patches in '{file_path}'.")
    patch = spool[0]
    arr = np.asarray(patch.data, dtype=np.float64)
    # Orient as (channel, time)
    dims = list(patch.dims)
    if len(dims) != 2:
        raise ValueError(f"Expected 2D patch from DASCore, got dims={dims}.")
    if dims[0] == "time":
        arr = arr.T
    time_coord = patch.coords.get("time")
    dt = float(time_coord.step / np.timedelta64(1, "s")) if time_coord is not None else None
    if dt is None or dt <= 0:
        raise ValueError("Could not determine valid sampling interval from DASCore patch.")
    fs = 1.0 / dt
    dist_coord = patch.coords.get("distance")
    dx = float(dist_coord.step) if dist_coord is not None else None
    return DASDataset(
        data=arr,
        sampling_rate_hz=fs,
        channel_spacing_m=dx,
        units=str(patch.attrs.get("data_units", "unknown")),
        source_name=source_name or Path(file_path).name,
        data_category="REAL",
        metadata={"dascore_attrs": dict(patch.attrs)},
    )


def ensure_sample_dataset_file() -> Path:
    """Create and return the path to a reproducible sample synthetic NPZ dataset on disk."""
    sample_path = config.SAMPLE_DATA_DIR / "cablesense_sample_synthetic.npz"
    if not sample_path.exists():
        ds = generate_synthetic_das(
            SyntheticConfig(
                num_channels=128,
                duration_s=30.0,
                sampling_rate_hz=100.0,
                num_weak_events=2,
                num_strong_events=1,
                num_impulsive_events=1,
                random_seed=config.DEFAULT_RANDOM_SEED,
            )
        )
        np.savez_compressed(
            sample_path,
            data=ds.data,
            sampling_rate_hz=np.array(ds.sampling_rate_hz),
            channel_spacing_m=np.array(ds.channel_spacing_m or 10.0),
            validity_mask=ds.validity_mask,
            data_category=np.array("SYNTHETIC"),
            gt_onsets=np.array([e.onset_time_s for e in ds.ground_truth_events]),
            gt_ends=np.array([e.end_time_s for e in ds.ground_truth_events]),
            gt_ch_start=np.array([e.channel_start for e in ds.ground_truth_events]),
            gt_ch_end=np.array([e.channel_end for e in ds.ground_truth_events]),
        )
    return sample_path


def load_sample_dataset() -> DASDataset:
    """Load the built-in synthetic sample dataset (explicitly labeled SYNTHETIC)."""
    path = ensure_sample_dataset_file()
    ds = load_npz(path, source_name="Built-in Sample (SYNTHETIC)")
    ds.data_category = "SYNTHETIC"
    ds.units = "synthetic strain-rate (a.u.)"
    ds.metadata["synthetic"] = True
    ds.metadata["simulation_disclaimer"] = (
        "SYNTHETIC SAMPLE DATA: Controlled simulation for platform verification, not real field data."
    )
    return ds


def load_real_sample_dataset() -> Optional[DASDataset]:
    """Load the bundled real-life Ridgecrest North M2.67 DAS earthquake excerpt if present."""
    real_path = config.DATA_DIR / "real" / "ridgecrest_ci37280444_excerpt.npz"
    if not real_path.exists():
        return None
    ds = load_npz(
        real_path,
        sampling_rate_hz=100.0,
        channel_spacing_m=8.0,
        source_name="Ridgecrest North M2.67 (ci37280444, REAL)",
    )
    ds.data_category = "REAL"
    ds.units = "microstrain/s"
    ds.metadata["event_id"] = "ci37280444"
    ds.metadata["magnitude_ml"] = 2.67
    ds.metadata["catalog_origin_in_excerpt_s"] = 15.0
    return ds
