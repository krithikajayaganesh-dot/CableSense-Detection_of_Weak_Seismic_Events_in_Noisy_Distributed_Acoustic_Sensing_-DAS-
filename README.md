# CableSense

**Software-Based Detection of Weak Seismic Events in Noisy Distributed Acoustic Sensing (DAS) Data**

---

## 1. Project Introduction

CableSense is a modular, Python-based signal-processing and scientific visualization platform designed to evaluate lightweight event-detection algorithms on Distributed Acoustic Sensing (DAS) data. The platform operates completely offline on recorded public DAS datasets or controlled synthetic simulations without requiring optical interrogator hardware or external APIs.

> **Research Integrity Notice:** CableSense is a research prototype for investigating digital signal processing (DSP) and spatial coherence methods. It explicitly distinguishes **REAL**, **SYNTHETIC**, and **DEGRADED** data categories and is **not** an operational earthquake prediction or certified early-warning system.

---

## 2. Problem Statement

Distributed Acoustic Sensing converts standard optical fibers into dense arrays of virtual strain/strain-rate sensors. While DAS recordings capture seismic wavefields, weak events are frequently masked by anthropogenic noise (traffic, construction, machinery), channel-to-channel coupling variability, dead or saturated channels, and missing sample intervals. Conventional fixed-threshold energy detectors suffer from elevated false alarms or missed detections when background noise varies over time or across channels.

---

## 3. Research Objectives

1. Build a reproducible Python pipeline to load, validate, inspect, and visualize 2D multichannel DAS matrices $X \in \mathbb{R}^{C \times T}$.
2. Implement baseline DSP preprocessing: detrending, normalization, zero-phase Butterworth band-pass filtering, discrete wavelet denoising, FFT/PSD analysis, and STFT spectrograms.
3. Compare three detectors under identical test conditions:
   - **Detector A:** Conventional fixed-threshold short-time energy.
   - **Detector B:** Adaptive local-noise threshold using rolling median and Median Absolute Deviation (MAD).
   - **Detector C:** Adaptive local-noise threshold enhanced by spatial neighborhood coherence.
4. Stress-test detector robustness under controlled Gaussian noise, colored noise, impulsive spikes, corrupted channels, data gaps, and weak-event amplitude scaling.
5. Quantitatively evaluate event-level Precision, Recall, F1 score, false alarms per minute, onset timing error, and runtime.

---

## 4. System Architecture

```text
CableSense/
├── app.py                     # Streamlit entry point & multipage navigation
├── config.py                  # Global constants, defaults, and dark scientific palette
├── requirements.txt
├── README.md
├── core/
│   ├── models.py              # DASDataset, GroundTruthEvent, DetectedEvent, ValidationReport
│   ├── data_loader.py         # CSV, NPY, NPZ, HDF5, sample loader, optional DASCore
│   ├── data_validator.py      # Shape, NaN/Inf, channel integrity & filter validation
│   ├── synthetic_generator.py # Controlled linear-moveout synthetic DAS generator
│   ├── preprocessing.py       # Mean/linear detrending & global/channel/robust normalization
│   ├── filtering.py           # Zero-phase SOS Butterworth band-pass filter
│   ├── wavelet_denoising.py   # PyWavelets universal soft/hard thresholding
│   ├── feature_extraction.py  # FFT, Welch PSD, STFT spectrogram, vectorized short-time energy
│   ├── energy_detector.py     # Detector A (Fixed threshold)
│   ├── adaptive_detector.py   # Detector B (Rolling median + MAD with 2-pass censoring)
│   ├── spatial_detector.py    # Detector C (Adaptive + neighborhood spatial support)
│   ├── event_postprocessing.py# Temporal merging & cross-channel connected-component grouping
│   ├── noise_simulator.py     # Controlled degradation experiments A–F
│   ├── metrics.py             # One-to-one event matching & quantitative metrics
│   └── experiment_manager.py  # Reproducible experiment runner, parameter sweeps, CSV/JSON export
├── visualization/             # Interactive Plotly charts (heatmaps, waveforms, spectra, curves)
├── pages/                     # 8 Streamlit dashboard pages
├── tests/                     # Pytest suite for all core modules and page imports
├── data/                      # sample/ and processed/
└── exports/                   # plots/ and reports/
```

---

## 5. Technology Stack

- **Python 3.11+** (tested on Python 3.14)
- **NumPy** & **SciPy** (vectorized DSP, SOS filtering, Welch PSD, spectrograms, morphological grouping)
- **PyWavelets** (discrete wavelet denoising)
- **h5py** (HDF5 dataset inspection and loading)
- **Pandas** & **scikit-learn**
- **Plotly** & **Matplotlib** (interactive dark-theme scientific visualizations)
- **Streamlit** (8-page interactive research dashboard)
- **pytest** (automated verification)
- **DASCore** (optional, gracefully bypassed if not installed)

---

## 6. DSP Concepts Used

- **Linear & Mean Detrending:** Removes DC offsets and slow thermal/laser drift without altering valid-mask bookkeeping.
- **Zero-Phase SOS Filtering:** Forward-backward second-order-section Butterworth filtering (`scipy.signal.sosfiltfilt`) avoids phase distortion on event onset times (offline, non-causal operation).
- **Discrete Wavelet Denoising:** Multiresolution decomposition with universal threshold estimated robustly from finest-level detail coefficients.
- **Frequency vs. Time-Frequency Analysis:** FFT and Welch PSD measure global spectral power, while STFT spectrograms resolve transient seismic bursts in both time and frequency.
- **Two-Pass Background Estimation (CFAR-style Censoring):** Prevents large candidate events from inflating local rolling median and MAD background estimates.

---

## 7. Mathematical Formulation

### Z-Score Normalization
For channel $c$ with valid samples $\Omega_c$:

$$z[c, n] = \frac{x[c, n] - \mu_c}{\sigma_c}, \quad \mu_c = \frac{1}{|\Omega_c|}\sum_{n \in \Omega_c} x[c, n], \quad \sigma_c = \sqrt{\frac{1}{|\Omega_c|}\sum_{n \in \Omega_c} (x[c, n] - \mu_c)^2}$$

### Band-Pass Filtering
An $N$-th order Butterworth filter with magnitude response:

$$|H(j\omega)|^2 = \frac{1}{1 + \left(\frac{\omega^2 - \omega_0^2}{\omega \cdot \Delta\omega}\right)^{2N}}$$

is factorized into Second-Order Sections (SOS) and applied forward-backward for zero phase ($|H_{\text{eff}}(j\omega)| = |H(j\omega)|^2$, zero group delay).

### Short-Time Energy
With sliding window length $N_w$ and valid-sample indicator $m[c, k] \in \{0, 1\}$:

$$E[c, n] = \frac{1}{\sum_{k=0}^{N_w-1} m[c, n-k]} \sum_{k=0}^{N_w-1} m[c, n-k]\, x^2[c, n-k]$$

### Adaptive Rolling Median / MAD Threshold
Using local background window $W_{\text{bg}}$ around frame $n$:

$$B[c, n] = \operatorname{median}_{k \in W_{\text{bg}}(n)} E[c, k], \quad \operatorname{MAD}[c, n] = \operatorname{median}_{k \in W_{\text{bg}}(n)} \left|E[c, k] - B[c, n]\right|$$

$$\theta[c, n] = \max\!\left(\theta_{\min},\; B[c, n] + \lambda \cdot 1.4826\,\operatorname{MAD}[c, n]\right)$$

### Spatial Neighborhood Support
Over valid channels in neighborhood $\mathcal{N}(c) = \{j : |j - c| \le R\}$ with moveout lag tolerance $\pm L$:

$$S(c, t) = \frac{1}{|\mathcal{N}_{\text{valid}}(c, t)|} \sum_{j \in \mathcal{N}_{\text{valid}}(c, t)} \max_{|\delta| \le L} D_{\text{temp}}(j, t + \delta)$$

### Event-Level Evaluation Metrics
Using greedy minimum-error one-to-one matching within onset tolerance $\tau$ (default $0.5\text{ s}$):

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

$$\text{Onset Timing Error} = \hat{t}_{\text{onset}} - t_{\text{onset}}^{\text{GT}}, \quad \text{Mean Absolute Onset Error} = \frac{1}{TP}\sum_{i=1}^{TP} \left|\hat{t}_{\text{onset},i} - t_{\text{onset},i}^{\text{GT}}\right|$$

---

## 8. Dataset Information

- **Built-in Sample (`data/sample/cablesense_sample_synthetic.npz`):** 128 channels $\times$ 3000 samples @ 100 Hz (30 s), explicitly tagged `SYNTHETIC`, with 4 ground-truth events.
- **Custom Synthetic Generator:** Configurable channels, duration, sampling rate, weak/strong/impulsive events, linear moveout velocity, noise profiles, and channel corruption.
- **Real DAS Uploads:** Supports `.csv`, `.npy`, `.npz`, and `.h5`/`.hdf5` (interactive dataset selection and attribute inspection), plus optional DASCore formats.

---

## 9. Installation Instructions

```bash
cd CableSense
pip install -r requirements.txt
```

*(Optional)* To enable additional field DAS formats via DASCore:
```bash
pip install dascore
```

---

## 10. How to Run the Application

Launch the Streamlit dashboard locally:

```bash
streamlit run app.py
```

Run the automated test suite:

```bash
pytest -v
```

---

## 11. How to Upload Data

1. Open the **Data Explorer** page and select the **Upload DAS File** tab.
2. Upload a `.csv`, `.npy`, `.npz`, or `.h5`/`.hdf5` file.
3. For HDF5 files, inspect the discovered 2D datasets and metadata attributes, then choose the signal dataset path explicitly.
4. Provide or confirm the sampling rate (Hz), optional channel spacing (m), and matrix orientation (`channels x samples` or transposed).
5. Review the **Validation Report** (NaN/Inf counts, zero/constant channels, and inferred vs. verified metadata).

---

## 12. How to Run Experiments

1. **Single Run:** Use **Overview** ("Run Benchmark Comparison") or **Event Detection** ("Run & Compare All 3 Detectors").
2. **Noise & Degradation Stress Tests:** Open **Noise Laboratory**, configure Gaussian/colored noise, impulsive spikes, corrupted channels, missing data gaps, or weak-event scaling, click **Apply Degradation**, and run detector comparison.
3. **Parameter Sweeps:** Open **Performance Evaluation** and execute a sweep across noise, corruption, missing data, or event amplitude to generate empirical curves.
4. **Reproducible Logging & Export:** Save runs in **Experiment Center** (JSON + CSV) and download full Markdown reports from **Research Report**.

---

## 13. How to Interpret Evaluation Metrics

- **Precision:** Fraction of detected events matching a true event (low precision indicates excessive false alarms).
- **Recall:** Fraction of ground-truth events successfully detected (low recall indicates missed weak events).
- **F1 Score:** Harmonic mean balancing Precision and Recall.
- **FA / min:** False positive rate normalized by recording duration in minutes.
- **Mean |Onset Err| (s):** Temporal accuracy of detected event start times relative to ground truth.
- **Runtime (s):** Wall-clock execution time of each detector on the laptop CPU.

---

## 14. Limitations

- Zero-phase Butterworth filtering (`sosfiltfilt`) requires the full recording window (offline/non-causal).
- Spatial coherence rejects isolated single-channel glitches, but spatially coherent non-seismic disturbances (e.g., passing vehicles) can still trigger detections.
- Synthetic waveforms use simplified linear moveout and do not model 3D heterogeneous scattering or fiber gauge-length transfer functions.
- Confidence scores are uncalibrated algorithmic indicators, not statistical probabilities.
- Unlabeled real DAS recordings cannot yield supervised Precision/Recall/F1 metrics without external event catalogs.

---

## 15. Future Improvements

- Frequency-wavenumber ($f\text{-}k$) domain velocity filtering to separate slow traffic waves from fast seismic body waves.
- Causal streaming mode using buffered IIR filtering and online median estimation.
- Automated catalog cross-referencing for public labeled field DAS benchmarks (e.g., Ridgecrest, Brady Hot Springs, or FORGE datasets).
- Gauge-length strain-to-velocity conversion utilities when interrogator metadata is available.
