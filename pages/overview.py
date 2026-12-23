"""Page 1 — Overview: Platform status, research scope, workflow diagram, and run summary."""

from __future__ import annotations

import streamlit as st

from core.data_loader import load_sample_dataset
from core.experiment_manager import run_single_experiment
from pages import (
    get_active_dataset,
    get_analysis_dataset,
    init_session_state,
    metrics_dict_to_df,
    render_category_badge,
    set_new_raw_dataset,
)


def render() -> None:
    init_session_state()
    active_ds = get_active_dataset()
    analysis_ds = get_analysis_dataset()

    st.title("CableSense — Weak Seismic Event Detection in Noisy DAS Data")
    st.markdown(
        "Software-only DSP research platform investigating whether **adaptive local-noise "
        "estimation + spatial channel coherence** improves weak seismic-like event detection "
        "under changing noise, corrupted channels, and missing data."
    )
    st.info(
        "**Research Scope Notice:** CableSense is an experimental signal-processing prototype. "
        "It distinguishes **REAL**, **SYNTHETIC**, and **DEGRADED** datasets explicitly and does not "
        "provide operational earthquake prediction or certified early warning."
    )

    badge = render_category_badge(active_ds.data_category)
    st.markdown(f"**Active Dataset:** `{active_ds.source_name}` &nbsp; {badge}", unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Channels", active_ds.num_channels)
    c2.metric("Sampling Rate", f"{active_ds.sampling_rate_hz:.1f} Hz")
    c3.metric("Duration", f"{active_ds.duration_s:.1f} s")

    proc_status = "Processed" if st.session_state["processed_dataset"] is not None else "Unprocessed"
    c4.metric("Processing Status", proc_status)

    det_results = st.session_state.get("detection_results", {})
    if det_results:
        total_by_spatial = len(det_results.get("Adaptive + Spatial").events) if "Adaptive + Spatial" in det_results else sum(len(r.events) for r in det_results.values())
        c5.metric("Detected Events (Prop.)", total_by_spatial)
    else:
        c5.metric("Detected Events", "Not run")

    st.divider()
    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.subheader("Four-Stage Experimental Workflow")
        st.markdown(
            """
            1. **Data Preparation & Inspection** — Load CSV / NPY / NPZ / HDF5 (or DASCore) recordings, or generate controlled synthetic multichannel DAS waveforms with known moveout and ground truth.
            2. **Baseline Signal Processing** — Apply detrending, normalization, zero-phase Butterworth band-pass filtering, optional wavelet denoising, and inspect FFT/PSD & spectrograms.
            3. **Detection & Spatial Coherence** — Compare **Fixed Threshold (A)**, **Adaptive Median/MAD Threshold (B)**, and **Adaptive + Spatial Coherence (C)** on identical inputs.
            4. **Noise Lab & Quantitative Evaluation** — Stress-test under Gaussian/colored noise, impulsive spikes, dead/saturated channels, data gaps, and weak-event scaling; compute Precision, Recall, F1, FA/min, onset error, and runtime.
            """
        )

    with col_right:
        st.subheader("Quick Actions")
        if st.button("Load Built-in Sample (SYNTHETIC)", use_container_width=True):
            set_new_raw_dataset(load_sample_dataset())
            st.success("Loaded built-in synthetic sample dataset.")
            st.rerun()

        if st.button("Run Benchmark Comparison (All 3 Detectors)", type="primary", use_container_width=True):
            with st.spinner("Running preprocessing and all 3 detectors..."):
                pp_cfg = st.session_state["processing_config"]
                proc_ds, results, metrics, record = run_single_experiment(
                    raw_dataset=active_ds,
                    preprocessing_kwargs=pp_cfg,
                    fixed_cfg=st.session_state["fixed_cfg"],
                    adaptive_cfg=st.session_state["adaptive_cfg"],
                    spatial_cfg=st.session_state["spatial_cfg"],
                    notes="Quick benchmark from Overview page",
                )
                st.session_state["processed_dataset"] = proc_ds
                st.session_state["detection_results"] = results
                st.session_state["evaluation_metrics"] = metrics
                st.session_state["last_experiment"] = record
                st.session_state["saved_experiments"].append(record)
            st.success("Benchmark completed! Results populated across Event Detection & Evaluation pages.")
            st.rerun()

        last_exp = st.session_state.get("last_experiment")
        if last_exp is not None:
            st.caption(
                f"Last run: `{last_exp.experiment_id}` ({last_exp.data_category}) at {last_exp.timestamp[:19]} UTC"
            )
        else:
            st.caption("No experiment executed yet in this session.")

    st.divider()
    st.subheader("Detector Comparison Summary")
    eval_metrics = st.session_state.get("evaluation_metrics", {})
    if eval_metrics:
        df = metrics_dict_to_df(eval_metrics)
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.warning(
            "No detector comparison results available yet. Click **Run Benchmark Comparison** above "
            "or navigate to **Event Detection** to execute the detectors."
        )
