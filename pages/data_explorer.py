"""Page 2 — Data Explorer: Upload files, generate synthetic DAS, validate, and inspect heatmaps."""

from __future__ import annotations

import numpy as np
import streamlit as st

import config
from core.data_loader import (
    HAS_DASCORE,
    inspect_hdf5,
    load_csv,
    load_hdf5,
    load_npy,
    load_npz,
    load_real_sample_dataset,
    load_sample_dataset,
)
from core.data_validator import validate_das_dataset
from core.synthetic_generator import SyntheticConfig, generate_synthetic_das
from pages import get_active_dataset, init_session_state, render_category_badge, set_new_raw_dataset
from visualization.heatmap import plot_channel_failure_map, plot_das_heatmap
from visualization.waveform_plots import plot_single_waveform


def render() -> None:
    init_session_state()
    st.title("Data Explorer & Synthetic DAS Generator")

    tab_syn, tab_upload, tab_sample = st.tabs(
        ["Synthetic Generator", "Upload DAS File", "Built-in Sample"]
    )

    with tab_syn:
        st.caption(
            "Generates a simplified SYNTHETIC multichannel DAS matrix X[channel, time] with linear moveout. "
            "Explicitly labeled SYNTHETIC — not real earthquake data."
        )
        c1, c2, c3, c4 = st.columns(4)
        n_ch = c1.number_input("Channels", min_value=16, max_value=1024, value=config.DEFAULT_NUM_CHANNELS, step=16)
        dur_s = c2.number_input("Duration (s)", min_value=5.0, max_value=180.0, value=config.DEFAULT_DURATION_S, step=5.0)
        fs_hz = c3.number_input("Sampling Rate (Hz)", min_value=20.0, max_value=1000.0, value=config.DEFAULT_SAMPLING_RATE_HZ, step=10.0)
        dx_m = c4.number_input("Channel Spacing (m)", min_value=1.0, max_value=100.0, value=config.DEFAULT_CHANNEL_SPACING_M, step=1.0)

        c5, c6, c7, c8 = st.columns(4)
        n_weak = c5.number_input("Weak Events", min_value=0, max_value=10, value=2)
        n_strong = c6.number_input("Strong Events", min_value=0, max_value=10, value=1)
        n_imp = c7.number_input("Impulsive Events", min_value=0, max_value=10, value=1)
        weak_amp = c8.slider("Weak Event Amp", min_value=0.1, max_value=2.0, value=0.55, step=0.05)

        c9, c10, c11, c12 = st.columns(4)
        ev_freq = c9.slider("Event Freq (Hz)", min_value=2.0, max_value=40.0, value=10.0, step=1.0)
        v_app = c10.number_input("Apparent Velocity (m/s)", min_value=200.0, max_value=5000.0, value=1200.0, step=100.0)
        noise_int = c11.slider("Noise Intensity", min_value=0.05, max_value=2.0, value=0.35, step=0.05)
        noise_type = c12.selectbox("Noise Type", ["mixed", "gaussian", "colored"])

        c13, c14 = st.columns(2)
        n_corr = c13.number_input("Corrupted Channels", min_value=0, max_value=100, value=6)
        seed = c14.number_input("Random Seed", min_value=0, max_value=99999, value=config.DEFAULT_RANDOM_SEED)

        if st.button("Generate Synthetic Dataset", type="primary"):
            syn_cfg = SyntheticConfig(
                num_channels=int(n_ch),
                duration_s=float(dur_s),
                sampling_rate_hz=float(fs_hz),
                channel_spacing_m=float(dx_m),
                num_weak_events=int(n_weak),
                num_strong_events=int(n_strong),
                num_impulsive_events=int(n_imp),
                weak_amplitude=float(weak_amp),
                event_freq_hz=float(ev_freq),
                apparent_velocity_mps=float(v_app),
                noise_intensity=float(noise_int),
                noise_type=str(noise_type),
                num_corrupted_channels=int(n_corr),
                random_seed=int(seed),
            )
            with st.spinner("Generating synthetic multichannel DAS recording..."):
                ds = generate_synthetic_das(syn_cfg)
            set_new_raw_dataset(ds)
            st.success(f"Generated {ds.source_name} with {len(ds.ground_truth_events)} ground-truth events.")

    with tab_upload:
        st.caption(
            f"Supported formats: CSV, NPY, NPZ, HDF5 (.h5/.hdf5). "
            f"DASCore installed: {'Yes' if HAS_DASCORE else 'No (fallback loaders active)'}."
        )
        uploaded = st.file_uploader(
            "Upload DAS recording",
            type=["csv", "npy", "npz", "h5", "hdf5"],
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            ext = uploaded.name.lower().rsplit(".", 1)[-1]
            col_u1, col_u2, col_u3 = st.columns(3)
            user_fs = col_u1.number_input("Sampling Rate (Hz, if not in file)", min_value=0.0, value=100.0, step=10.0)
            user_dx = col_u2.number_input("Channel Spacing (m, optional)", min_value=0.0, value=10.0, step=1.0)
            transpose_flag = col_u3.checkbox("Transpose matrix (columns = channels)", value=False)

            selected_h5_path = None
            if ext in ("h5", "hdf5"):
                try:
                    h5_info = inspect_hdf5(raw_bytes)
                    st.write("Detected HDF5 datasets:")
                    st.json(h5_info["datasets"])
                    two_d_paths = [d["path"] for d in h5_info["datasets"] if d["ndim"] == 2]
                    if two_d_paths:
                        selected_h5_path = st.selectbox("Select 2D Signal Dataset", two_d_paths)
                    else:
                        st.error("No 2D datasets found in this HDF5 file.")
                except Exception as exc:
                    st.error(f"HDF5 inspection error: {exc}")

            if st.button("Load Uploaded Dataset", type="primary"):
                try:
                    dx_val = float(user_dx) if user_dx > 0 else None
                    fs_val = float(user_fs) if user_fs > 0 else None
                    if ext == "csv":
                        ds = load_csv(raw_bytes, sampling_rate_hz=fs_val, channel_spacing_m=dx_val, transpose=transpose_flag, source_name=uploaded.name)
                    elif ext == "npy":
                        ds = load_npy(raw_bytes, sampling_rate_hz=fs_val, channel_spacing_m=dx_val, transpose=transpose_flag, source_name=uploaded.name)
                    elif ext == "npz":
                        ds = load_npz(raw_bytes, sampling_rate_hz=fs_val, channel_spacing_m=dx_val, transpose=transpose_flag, source_name=uploaded.name)
                    elif ext in ("h5", "hdf5"):
                        ds = load_hdf5(raw_bytes, dataset_path=selected_h5_path, sampling_rate_hz=fs_val, channel_spacing_m=dx_val, transpose=transpose_flag, source_name=uploaded.name)
                    else:
                        raise ValueError(f"Unsupported extension .{ext}")
                    set_new_raw_dataset(ds)
                    st.success(f"Loaded REAL dataset '{ds.source_name}' ({ds.num_channels} x {ds.num_samples}).")
                except Exception as exc:
                    st.error(f"Failed to load file: {exc}")

    with tab_sample:
        st.write("Load the built-in 128-channel x 30s synthetic DAS sample stored in `data/sample/`, or the real-life Ridgecrest North M2.67 earthquake DAS excerpt (`data/real/`).")
        col_s1, col_s2 = st.columns(2)
        if col_s1.button("Reset to Built-in Sample Dataset (SYNTHETIC)", use_container_width=True):
            set_new_raw_dataset(load_sample_dataset())
            st.success("Loaded built-in synthetic sample dataset.")
        if col_s2.button("Load Real Ridgecrest M2.67 DAS Excerpt (REAL)", type="primary", use_container_width=True):
            real_ds = load_real_sample_dataset()
            if real_ds is not None:
                set_new_raw_dataset(real_ds)
                st.success("Loaded REAL Ridgecrest North M2.67 earthquake DAS excerpt (256 ch x 45s @ 100 Hz).")
            else:
                st.warning("Real excerpt file not found in data/real/.")

    st.divider()
    ds = get_active_dataset()
    st.markdown(f"### Active Dataset Inspection &nbsp; {render_category_badge(ds.data_category)}", unsafe_allow_html=True)

    report = validate_das_dataset(ds)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Shape (Ch x Samp)", f"{ds.num_channels} x {ds.num_samples}")
    m2.metric("Sampling Rate", f"{ds.sampling_rate_hz:.2f} Hz")
    m3.metric("Valid Samples", f"{100.0 * report.valid_sample_fraction:.2f}%")
    m4.metric("NaN / Inf Count", f"{report.num_nan} / {report.num_inf}")
    m5.metric("Zero / Const Ch", f"{len(report.zero_channels)} / {len(report.constant_channels)}")

    for err in report.errors:
        st.error(err)
    for warn in report.warnings:
        st.warning(warn)

    # Interactive visualization controls
    ctrl1, ctrl2, ctrl3 = st.columns(3)
    ch_selected = ctrl1.slider("Inspect Channel", min_value=0, max_value=max(0, ds.num_channels - 1), value=min(ds.num_channels // 2, max(0, ds.num_channels - 1)))
    ch_range = ctrl2.slider("Heatmap Channel Range", min_value=0, max_value=max(0, ds.num_channels - 1), value=(0, max(0, ds.num_channels - 1)))
    t_range = ctrl3.slider("Time Window (s)", min_value=0.0, max_value=float(max(1.0, ds.duration_s)), value=(0.0, float(max(1.0, ds.duration_s))), step=0.5)

    st.plotly_chart(
        plot_das_heatmap(
            ds,
            channel_range=ch_range,
            time_range=t_range,
            ground_truth_events=ds.ground_truth_events,
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_single_waveform(
            ds,
            channel_idx=ch_selected,
            time_range=t_range,
            ground_truth_events=ds.ground_truth_events,
        ),
        use_container_width=True,
    )

    col_stat, col_health = st.columns([1.0, 1.5])
    with col_stat:
        st.subheader("Amplitude Statistics (Valid Samples)")
        mask = ds.validity_mask if ds.validity_mask is not None else np.isfinite(ds.data)
        valid_vals = ds.data[mask]
        if valid_vals.size > 0:
            stats_data = {
                "Metric": ["Mean", "Std Dev", "Median", "MAD", "Min", "Max", "99th Percentile |x|"],
                "Value": [
                    f"{np.mean(valid_vals):.5f}",
                    f"{np.std(valid_vals):.5f}",
                    f"{np.median(valid_vals):.5f}",
                    f"{np.median(np.abs(valid_vals - np.median(valid_vals))):.5f}",
                    f"{np.min(valid_vals):.5f}",
                    f"{np.max(valid_vals):.5f}",
                    f"{np.percentile(np.abs(valid_vals), 99):.5f}",
                ],
            }
            st.dataframe(stats_data, use_container_width=True, hide_index=True)
        with st.expander("Dataset Metadata"):
            st.json(ds.metadata)
    with col_health:
        st.plotly_chart(plot_channel_failure_map(ds), use_container_width=True)
