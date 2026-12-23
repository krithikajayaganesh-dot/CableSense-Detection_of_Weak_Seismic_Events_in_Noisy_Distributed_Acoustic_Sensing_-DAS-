# CableSense — Mid-Term Project Report

## 1. Project Title & Team Members
- **Project Title:** **CableSense** — *Software-Based Detection of Weak Seismic Events in Noisy Distributed Acoustic Sensing (DAS) Data*
- **Team Members:** `[Enter Student / Team Member Name(s) and Roll/ID Number(s)]`
- **Project Type / Scope:** Offline DSP & scientific visualization research prototype (`REAL`, `SYNTHETIC`, and `DEGRADED` data categories; not an operational earthquake early-warning system).

---

## 2. Problem Statement & Objectives

### Problem Statement
Distributed Acoustic Sensing (DAS) converts standard optical fibers into dense arrays of virtual strain/strain-rate sensors. However, weak seismic events are frequently masked by time-varying anthropogenic noise (traffic, machinery), channel-to-channel coupling variability, dead or saturated channels, and missing sample intervals. Conventional fixed-threshold energy detectors suffer from elevated false alarms or missed detections when background noise varies over time or across channels.

### Objectives
1. Build a reproducible Python pipeline to load, validate, inspect, and visualize 2D multichannel DAS matrices $X \in \mathbb{R}^{C \times T}$ (CSV, NPY, NPZ, HDF5, and optional DASCore).
2. Implement baseline DSP preprocessing: mean/linear detrending, global/channel/robust normalization, zero-phase Butterworth band-pass filtering (`sosfiltfilt`), discrete wavelet denoising, and FFT/Welch PSD/STFT spectrogram analysis.
3. Implement and compare three detectors under identical inputs:
   - **Detector A:** Conventional fixed-threshold short-time energy.
   - **Detector B:** Adaptive local-noise threshold using rolling median and Median Absolute Deviation (MAD).
   - **Detector C:** Adaptive local-noise threshold enhanced by spatial neighborhood coherence.
4. Stress-test detector robustness under controlled Gaussian noise, colored noise, impulsive spikes, corrupted channels, missing data gaps, and weak-event amplitude scaling.
5. Quantitatively evaluate event-level Precision, Recall, F1 score, false alarms per minute, onset timing error, and runtime inside an interactive 8-page Streamlit research dashboard.

---

## 3. Approach & Methodology Planned

CableSense follows a four-stage modular software pipeline:

1. **Data Preparation & Validation (`core/data_loader.py`, `core/data_validator.py`, `core/synthetic_generator.py`)**
   - Strictly tags datasets as `REAL`, `SYNTHETIC`, or `DEGRADED`.
   - Tracks NaN/Inf/corrupted samples in a boolean `validity_mask`.
   - Generates controlled synthetic multichannel recordings using a linear moveout model with known ground-truth events.
2. **Baseline Signal Processing (`core/preprocessing.py`, `core/filtering.py`, `core/wavelet_denoising.py`, `core/feature_extraction.py`)**
   - Non-mutating detrending, normalization, zero-phase SOS Butterworth band-pass filtering (`1–25 Hz` default), PyWavelets universal soft/hard thresholding, and mask-aware vectorized short-time energy.
3. **Detection & Spatial Grouping (`core/energy_detector.py`, `core/adaptive_detector.py`, `core/spatial_detector.py`, `core/event_postprocessing.py`)**
   - Detector B applies two-pass CFAR-style outlier censoring so candidate events do not inflate local rolling median and MAD estimates.
   - Detector C computes neighborhood spatial support $S(c, t)$ across valid channels within radius $R$ and moveout lag tolerance $\pm L$, followed by temporal closing and cross-channel connected-component grouping.
4. **Controlled Stress Testing & Evaluation (`core/noise_simulator.py`, `core/metrics.py`, `core/experiment_manager.py`)**
   - Runs reproducible degradation experiments and parameter sweeps.
   - Evaluates detections via greedy minimum-error one-to-one matching against ground truth and exports CSV/JSON/Markdown logs.

---

## 4. Work Completed So Far

### Implementation Progress (**~85% of Core Software / ~75–80% Overall**)
- **Core Pipeline (`core/`):** 15/15 modules implemented.
- **Dashboard & Visualization (`app.py`, `pages/`, `visualization/`):** All 8 Streamlit pages and 6 Plotly visualization modules implemented.
- **Automated Test Suite (`tests/`):** **21/21 pytest cases passing** (`9.19 s`), covering data loading, HDF5 ambiguity, preprocessing, filtering/wavelets, detectors, noise degradation, metrics, end-to-end experiment CSV export, and all 8 page imports/`render()` checks.
- **Generated Visible Outputs (`exports/`):**
  - Plots in `exports/plots/`: `das_sample_detections.png`, `detector_comparison_bar.png`, `noise_sweep_curves.png`, `sample_heatmap.html`, `degraded_detector_timeline.html`.
  - Reports & data in `exports/reports/`: `exp_baseline_sample.json`, `exp_degraded_stress.json`, `midterm_benchmark_results.csv`, `midterm_noise_sweep.csv`.

### Preliminary Results (Built-in Synthetic Sample & Degraded Stress Test)

| Scenario | Detector | TP / FP / FN | Precision | Recall | F1 Score | FA / min | Mean \|Onset Err\| (s) | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean Sample (`SYNTHETIC`) | Fixed Threshold (A) | 1 / 19 / 3 | 0.0500 | 0.2500 | 0.0833 | 38.0 | 0.1759 | 0.0884 |
| Clean Sample (`SYNTHETIC`) | Adaptive Threshold (B) | 4 / 38 / 0 | 0.0952 | 1.0000 | 0.1739 | 76.0 | 0.1226 | 1.0266 |
| Clean Sample (`SYNTHETIC`) | Adaptive + Spatial (C) | 3 / 4 / 1 | 0.4286 | 0.7500 | 0.5455 | 8.0 | 0.1356 | 1.0050 |
| Degraded (`DEGRADED`) | Fixed Threshold (A) | 2 / 22 / 2 | 0.0833 | 0.5000 | 0.1429 | 44.0 | 0.2961 | 0.0765 |
| Degraded (`DEGRADED`) | Adaptive Threshold (B) | 4 / 33 / 0 | 0.1081 | 1.0000 | 0.1951 | 66.0 | 0.2128 | 1.0404 |
| Degraded (`DEGRADED`) | Adaptive + Spatial (C) | 2 / 0 / 2 | 1.0000 | 0.5000 | 0.6667 | 0.0 | 0.2350 | 1.0893 |

*Degraded scenario: $\sigma = 0.6$ Gaussian noise, 10% corrupted channels, 5% random missing samples, and impulsive spikes (`seed=42`).*

- **Noise Sweep Finding ($\sigma \in \{0.0, 0.3, 0.6, 1.0, 1.4, 1.8\}$):** Detector C achieved peak $F_1 = 0.6667$ at $\sigma = 0.3$ and $0.6$ with `0.0 FA/min` for $\sigma \ge 0.6$, while Detector B maintained $0.75\text{–}1.00$ Recall at higher false-alarm rates ($14\text{–}76\text{ FA/min}$). At $\sigma \ge 1.0$, Detector C's Recall drops to `0.25`, highlighting the need for threshold tuning in high-noise regimes.

---

## 5. Challenges Faced & How They Were Addressed

1. **Background Estimate Inflation by Large Events:** Large arrivals inside a rolling window inflated local median/MAD thresholds. *Addressed* via two-pass CFAR-style outlier censoring and linear background interpolation in `core/adaptive_detector.py`.
2. **Missing Data vs. Zero Measurements:** Treating missing samples as zeros distorted energy and filtering outputs. *Addressed* by propagating a boolean `validity_mask` across `DASDataset`, mask-aware short-time energy normalization, and denominator exclusion in spatial support (`core/spatial_detector.py`).
3. **Heterogeneous DAS File Formats:** Users may upload headerless/headered CSVs, transposed matrices, or multi-dataset HDF5 files without `dascore` installed. *Addressed* via automatic CSV header/time-axis detection, `inspect_hdf5()` dataset selection, `inferred_fields` tracking, and graceful `dascore` fallback (`core/data_loader.py`).
4. **Duplicate Multi-Channel Detections:** Counting each channel independently skews TP/FP metrics. *Addressed* via cross-channel connected-component grouping (`core/event_postprocessing.py`) and greedy one-to-one event matching (`core/metrics.py`).

---

## 6. Remaining Work & Timeline for Completion

| Phase | Remaining Task | Status | Target Window |
|---|---|---|---|
| **1. Live UI & Browser QA** | Launch `streamlit run app.py` outside sandbox and verify all 8 pages, interactive Plotly charts, and file uploads in a browser. | Pending | `[Week X / Date]` |
| **2. Detector Parameter Tuning** | Tune Detector C (`sensitivity_lambda`, `min_spatial_support`) to improve Recall at high noise ($\sigma \ge 1.0$) while keeping low FA/min. | Pending | `[Week X+1 / Date]` |
| **3. Real Field DAS Testing** | Evaluate ingestion and qualitative detection on public field DAS datasets (CSV/HDF5, optional `dascore`). | Pending | `[Week X+2 / Date]` |
| **4. Version Control & Final Submission** | Initialize Git repository, finalize report/exports, and prepare final presentation. | Pending | `[Week X+3 / Date]` |

---

## 7. Overall Completion Percentage
- **Core Implementation Progress:** **~85%** (all core DSP, detectors, UI pages, visualizations, sample data, and 21/21 automated tests complete).
- **Overall Project Progress (including live UI QA, tuning, real-data evaluation & final documentation):** **~75–80%**.
