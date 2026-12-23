"""Tests for data loading, HDF5 inspection, validation, and sample loading."""

from __future__ import annotations

import io
import h5py
import numpy as np
import pytest

from core.data_loader import (
    inspect_hdf5,
    load_csv,
    load_hdf5,
    load_npy,
    load_npz,
    load_sample_dataset,
)
from core.data_validator import validate_das_dataset
from core.models import DASDataset


def test_load_valid_npy_and_invalid_dimensions() -> None:
    arr = np.random.default_rng(0).normal(size=(8, 200))
    buf = io.BytesIO()
    np.save(buf, arr)
    ds = load_npy(buf.getvalue(), sampling_rate_hz=100.0, source_name="test.npy")
    assert ds.num_channels == 8
    assert ds.num_samples == 200
    assert ds.sampling_rate_hz == 100.0
    assert ds.data_category == "REAL"

    # 1D array must fail cleanly
    buf_1d = io.BytesIO()
    np.save(buf_1d, np.zeros(50))
    with pytest.raises(ValueError, match="2D"):
        load_npy(buf_1d.getvalue(), sampling_rate_hz=100.0)


def test_load_csv_and_missing_rate() -> None:
    # Headerless numeric CSV
    csv_text = "0.1,0.2,0.3,0.4\n0.5,0.6,0.7,0.8\n"
    ds = load_csv(csv_text.encode("utf-8"), sampling_rate_hz=50.0, source_name="test.csv")
    assert ds.data.shape == (2, 4)
    assert ds.sampling_rate_hz == 50.0

    # Headered CSV with time column and transpose=True
    csv_hdr = "time,ch0,ch1\n0.00,1.0,2.0\n0.01,1.1,2.1\n0.02,1.2,2.2\n"
    ds_hdr = load_csv(csv_hdr.encode("utf-8"), transpose=True, source_name="hdr.csv")
    assert ds_hdr.data.shape == (2, 3)
    assert ds_hdr.sampling_rate_hz == pytest.approx(100.0)

    with pytest.raises(ValueError, match="Sampling rate"):
        load_csv(csv_text.encode("utf-8"), sampling_rate_hz=None)


def test_load_empty_and_nan_validation() -> None:
    ds_empty = DASDataset(data=np.empty((0, 0)), sampling_rate_hz=100.0)
    rep_empty = validate_das_dataset(ds_empty)
    assert not rep_empty.is_valid

    arr = np.ones((4, 100), dtype=np.float64)
    arr[0, 10:15] = np.nan
    arr[1, :] = 0.0
    ds = DASDataset(data=arr, sampling_rate_hz=100.0)
    rep = validate_das_dataset(ds)
    assert rep.is_valid
    assert rep.num_nan == 5
    assert 1 in rep.zero_channels
    assert not np.any(ds.validity_mask[0, 10:15])


def test_hdf5_inspection_and_ambiguity(tmp_path) -> None:
    h5_file = tmp_path / "multi.h5"
    with h5py.File(h5_file, "w") as f:
        d1 = f.create_dataset("raw_strain", data=np.zeros((10, 150)))
        d1.attrs["dt"] = 0.01
        f.create_dataset("auxiliary", data=np.ones((5, 50)))

    info = inspect_hdf5(h5_file)
    assert len(info["datasets"]) == 2

    # Ambiguous without dataset_path
    with pytest.raises(ValueError, match="Ambiguous HDF5"):
        load_hdf5(h5_file)

    ds = load_hdf5(h5_file, dataset_path="raw_strain")
    assert ds.data.shape == (10, 150)
    assert ds.sampling_rate_hz == pytest.approx(100.0)
    assert any("dt" in fld for fld in ds.inferred_fields)


def test_load_npz_and_sample_dataset() -> None:
    ds_sample = load_sample_dataset()
    assert ds_sample.data_category == "SYNTHETIC"
    assert ds_sample.num_channels == 128
    assert ds_sample.num_samples == 3000
    assert len(ds_sample.ground_truth_events) == 4

    buf = io.BytesIO()
    np.savez(buf, signal=np.ones((4, 40)), sampling_rate_hz=np.array(80.0))
    ds_npz = load_npz(buf.getvalue())
    assert ds_npz.data.shape == (4, 40)
    assert ds_npz.sampling_rate_hz == 80.0
