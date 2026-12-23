"""Page 3 — Signal Processing Lab: Detrending, normalization, filtering, wavelets, FFT/PSD, spectrogram."""

from __future__ import annotations

import streamlit as st

import config
from core.data_validator import validate_filter_params
from core.experiment_manager import run_preprocessing_pipeline
from core.feature_extraction import compute_channel_spectrogram, compute_channel_spectrum
from core.wavelet_denoising import available_wavelets, wavelet_denoise_dataset
from pages import get_active_dataset, init_session_state
from visualization.frequency_plots import plot_spectrum_comparison
from visualization.spectrogram import plot_spectrogram
from visualization.waveform_plots import plot_waveform_comparison


def render() -> None:
    init_session_state()
    st.title("Signal Processing Laboratory")
    raw_ds = get_active_dataset()
    nyquist = 0.5 * raw_ds.sampling_rate_hz
    cfg = dict(st.session_state["processing_config"])

    with st.sidebar:
        st.header("Processing Parameters")
        detrend_method = st.selectbox("Detrending", ["linear", "mean", "none"], index=["linear", "mean", "none"].index(cfg.get("detrend_method", "linear")))
        norm_method = st.selectbox(
            "Normalization",
            ["none", "channel_zscore", "global_zscore", "robust_mad"],
            index=["none", "channel_zscore", "global_zscore", "robust_mad"].index(cfg.get("norm_method", "none")),
        )
        if norm_method in ("channel_zscore", "robust_mad"):
            st.caption("Note: Channel-wise scaling equalizes per-channel noise variance and removes absolute amplitude differences across channels.")

        st.subheader("Butterworth Band-Pass Filter")
        apply_bp = st.checkbox("Enable Band-Pass Filter", value=bool(cfg.get("apply_bandpass", True)))
        max_allowed = max(1.0, nyquist - 0.5)
        low_hz = st.number_input("Low Cutoff (Hz)", min_value=0.1, max_value=float(max_allowed), value=float(min(cfg.get("low_hz", 1.0), max_allowed - 0.5)), step=0.5)
        high_hz = st.number_input("High Cutoff (Hz)", min_value=0.5, max_value=float(max_allowed), value=float(min(cfg.get("high_hz", 25.0), max_allowed)), step=1.0)
        order = st.slider("Filter Order", min_value=1, max_value=8, value=int(cfg.get("filter_order", 4)))
        st.caption("Zero-phase SOS filtering (`sosfiltfilt`) is an offline, non-causal operation.")

        st.subheader("Wavelet Denoising")
        apply_wv = st.checkbox("Enable Wavelet Denoising", value=bool(cfg.get("apply_wavelet", False)))
        wavelets = available_wavelets()
        wv_name = st.selectbox("Wavelet", wavelets, index=wavelets.index(cfg.get("wavelet_name", "db4")) if cfg.get("wavelet_name", "db4") in wavelets else 0)
        wv_level = st.slider("Decomposition Level", min_value=1, max_value=6, value=int(cfg.get("wavelet_level", 3)))
        wv_mode = st.radio("Thresholding Mode", ["soft", "hard"], index=0 if cfg.get("wavelet_mode", "soft") == "soft" else 1, horizontal=True)

        st.subheader("2D f-k Velocity Filter")
        apply_fk = st.checkbox("Enable f-k Velocity Filter", value=bool(cfg.get("apply_fk_filter", False)))
        fk_vmin = st.slider("Min Apparent Velocity (m/s)", min_value=50.0, max_value=1000.0, value=float(cfg.get("fk_min_velocity_mps", 250.0)), step=25.0)
        st.caption("Attenuates slow coherent noise (e.g., traffic) while preserving fast seismic arrivals.")

        col_b1, col_b2 = st.columns(2)
        apply_clicked = col_b1.button("Apply", type="primary", use_container_width=True)
        reset_clicked = col_b2.button("Reset", use_container_width=True)

    if reset_clicked:
        st.session_state["processed_dataset"] = None
        st.session_state["detection_results"] = {}
        st.success("Reset to unprocessed active dataset.")

    if apply_clicked:
        try:
            if apply_bp:
                validate_filter_params(raw_ds.sampling_rate_hz, low_hz, high_hz, order, raw_ds.num_samples)
            new_cfg = {
                "detrend_method": detrend_method,
                "norm_method": norm_method,
                "apply_bandpass": apply_bp,
                "low_hz": float(low_hz),
                "high_hz": float(high_hz),
                "filter_order": int(order),
                "apply_wavelet": apply_wv,
                "wavelet_name": wv_name,
                "wavelet_level": int(wv_level),
                "wavelet_mode": wv_mode,
                "apply_fk_filter": apply_fk,
                "fk_min_velocity_mps": float(fk_vmin),
            }
            with st.spinner("Applying signal processing pipeline..."):
                proc_ds = run_preprocessing_pipeline(raw_ds, **new_cfg)
                st.session_state["processing_config"] = new_cfg
                st.session_state["processed_dataset"] = proc_ds
                st.session_state["detection_results"] = {}
            st.success("Signal processing applied cleanly.")
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    proc_ds = st.session_state.get("processed_dataset") or raw_ds
    st.caption(
        f"Displaying comparison between **Original ({raw_ds.data_category})** and "
        f"**{'Processed' if st.session_state.get('processed_dataset') is not None else 'Unprocessed (click Apply)'}**."
    )

    c1, c2, c3, c4 = st.columns(4)
    ch_idx = c1.slider("Channel", 0, max(0, raw_ds.num_channels - 1), min(raw_ds.num_channels // 2, max(0, raw_ds.num_channels - 1)))
    spec_win = c2.slider("Spectrogram Window (s)", 0.2, 4.0, 1.0, 0.2)
    spec_ov = c3.slider("Overlap", 0.1, 0.9, 0.75, 0.05)
    spec_fmax = c4.slider("Max Freq (Hz)", 5.0, float(nyquist), float(min(nyquist, 45.0)), 5.0)

    st.plotly_chart(
        plot_waveform_comparison(raw_ds, proc_ds, ch_idx, orig_label="Original", proc_label="Processed"),
        use_container_width=True,
    )

    orig_spec = compute_channel_spectrum(raw_ds, ch_idx)
    proc_spec = compute_channel_spectrum(proc_ds, ch_idx)
    st.plotly_chart(plot_spectrum_comparison(orig_spec, proc_spec, ch_idx), use_container_width=True)

    col_sg, col_info = st.columns([1.6, 1.0])
    with col_sg:
        sg = compute_channel_spectrogram(proc_ds, ch_idx, window_sec=spec_win, overlap_fraction=spec_ov, max_freq_hz=spec_fmax)
        st.plotly_chart(plot_spectrogram(sg, ch_idx), use_container_width=True)
    with col_info:
        st.subheader("Spectral & Wavelet Diagnostics")
        st.metric("Original Dominant Freq", f"{orig_spec.dominant_freq_hz:.2f} Hz")
        st.metric("Processed Dominant Freq", f"{proc_spec.dominant_freq_hz:.2f} Hz")
        if apply_wv and st.session_state.get("processed_dataset") is not None:
            _, wv_stats = wavelet_denoise_dataset(raw_ds, wavelet=wv_name, level=wv_level, threshold_mode=wv_mode)
            st.write(
                f"**Wavelet Stats:** `{wv_stats.wavelet}` (level {wv_stats.effective_level}), "
                f"mean threshold `{wv_stats.mean_threshold:.4f}`, "
                f"RMS residual `{wv_stats.rms_difference:.4f}`."
            )
            st.caption("Note: Wavelet denoising suppresses broadband noise but can attenuate weak coherent arrivals if thresholded aggressively.")
        st.info(
            "**FFT/PSD vs Spectrogram:** FFT and Welch PSD summarize average frequency content over the entire "
            "recording, whereas the STFT spectrogram tracks how spectral energy evolves over time—essential for "
            "localized transient seismic events."
        )
