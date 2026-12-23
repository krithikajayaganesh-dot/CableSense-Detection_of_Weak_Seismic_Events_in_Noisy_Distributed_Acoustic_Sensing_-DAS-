"""Page 5 — Noise Laboratory: Controlled degradation experiments A–F."""

from __future__ import annotations

import streamlit as st

import config
from core.experiment_manager import run_single_experiment
from core.noise_simulator import DegradationConfig, apply_degradation
from pages import (
    get_active_dataset,
    init_session_state,
    metrics_dict_to_df,
    render_category_badge,
)
from visualization.comparison_plots import plot_detector_timeline_comparison
from visualization.heatmap import plot_channel_failure_map, plot_das_heatmap
from visualization.waveform_plots import plot_waveform_comparison


def render() -> None:
    init_session_state()
    st.title("Noise & Data-Degradation Laboratory")
    st.caption(
        "Creates a separate DEGRADED dataset from the immutable original dataset. "
        "Missing samples are tracked explicitly in the validity mask."
    )

    raw_ds = st.session_state["raw_dataset"]
    active_ds = get_active_dataset()
    st.markdown(
        f"**Original:** `{raw_ds.source_name}` {render_category_badge(raw_ds.data_category)} "
        f"&nbsp; | &nbsp; **Active:** {render_category_badge(active_ds.data_category)}",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Degradation Controls")
        g_sigma = st.slider("Exp A: Gaussian Noise σ", 0.0, 3.0, 0.4, 0.1)
        c_sigma = st.slider("Exp B: Colored Noise σ", 0.0, 3.0, 0.0, 0.1)
        c_cut = st.slider("Colored Cutoff (Hz)", 1.0, 30.0, 10.0, 1.0)
        imp_rate = st.slider("Exp C: Impulsive Spikes / Ch", 0.0, 5.0, 0.0, 0.5)
        imp_frac = st.slider("Impulsive Channel Fraction", 0.0, 0.5, 0.05, 0.05)
        corr_frac = st.slider("Exp D: Corrupted Channel %", 0, 50, 10, 5) / 100.0
        rand_miss = st.slider("Exp E: Random Missing %", 0, 40, 0, 5) / 100.0
        n_gaps = st.slider("Continuous Time Gaps", 0, 5, 0, 1)
        gap_dur = st.slider("Time Gap Duration (s)", 0.2, 4.0, 1.0, 0.2)
        miss_ch_frac = st.slider("Missing Channel Interval %", 0, 30, 0, 5) / 100.0
        ev_scale = st.slider("Exp F: Event Amplitude Scale", 0.1, 1.5, 1.0, 0.05)
        seed = st.number_input("Degradation Seed", 0, 99999, config.DEFAULT_RANDOM_SEED)

    deg_cfg = DegradationConfig(
        gaussian_sigma=float(g_sigma),
        colored_sigma=float(c_sigma),
        colored_cutoff_hz=float(c_cut),
        impulsive_rate_per_channel=float(imp_rate),
        impulsive_channel_fraction=float(imp_frac),
        corrupted_channel_fraction=float(corr_frac),
        random_missing_fraction=float(rand_miss),
        num_time_gaps=int(n_gaps),
        time_gap_duration_s=float(gap_dur),
        missing_channel_interval_fraction=float(miss_ch_frac),
        event_amplitude_scale=float(ev_scale),
        random_seed=int(seed),
    )

    b1, b2, b3 = st.columns(3)
    if b1.button("Apply Degradation", type="primary", use_container_width=True):
        with st.spinner("Generating degraded dataset..."):
            deg_ds, deg_rep = apply_degradation(raw_ds, deg_cfg)
            st.session_state["degraded_dataset"] = deg_ds
            st.session_state["degradation_report"] = deg_rep
            st.session_state["degradation_config"] = deg_cfg
            st.session_state["processed_dataset"] = None
            st.session_state["detection_results"] = {}
            st.session_state["evaluation_metrics"] = {}
        st.success(f"Applied degradation: {100 * deg_rep.missing_fraction_total:.2f}% missing samples.")
        st.rerun()

    if b2.button("Reset Degradation", use_container_width=True):
        st.session_state["degraded_dataset"] = None
        st.session_state["degradation_report"] = None
        st.session_state["degradation_config"] = None
        st.session_state["processed_dataset"] = None
        st.session_state["detection_results"] = {}
        st.session_state["evaluation_metrics"] = {}
        st.success("Restored original immutable dataset.")
        st.rerun()

    if b3.button("Run Detector Comparison", use_container_width=True):
        target_ds = st.session_state["degraded_dataset"]
        if target_ds is None:
            target_ds, deg_rep = apply_degradation(raw_ds, deg_cfg)
            st.session_state["degraded_dataset"] = target_ds
            st.session_state["degradation_report"] = deg_rep
            st.session_state["degradation_config"] = deg_cfg
        with st.spinner("Running preprocessing and comparing all 3 detectors on degraded data..."):
            proc_ds, results, metrics, record = run_single_experiment(
                raw_dataset=raw_ds,
                preprocessing_kwargs=st.session_state["processing_config"],
                degradation_cfg=deg_cfg,
                fixed_cfg=st.session_state["fixed_cfg"],
                adaptive_cfg=st.session_state["adaptive_cfg"],
                spatial_cfg=st.session_state["spatial_cfg"],
                notes="Noise Lab detector comparison",
            )
            st.session_state["processed_dataset"] = proc_ds
            st.session_state["detection_results"] = results
            st.session_state["evaluation_metrics"] = metrics
            st.session_state["last_experiment"] = record
            st.session_state["saved_experiments"].append(record)
        st.success("Detector comparison completed on degraded dataset.")

    deg_ds = st.session_state.get("degraded_dataset")
    if deg_ds is None:
        st.info("Adjust degradation controls in the sidebar and click **Apply Degradation** to inspect before-and-after effects.")
        return

    rep = st.session_state.get("degradation_report")
    if rep is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Added Noise RMS", f"{rep.added_noise_rms:.4f}")
        c2.metric("Missing Data", f"{100.0 * rep.missing_fraction_total:.2f}%")
        c3.metric("Corrupted Channels", len(rep.corrupted_channels))
        c4.metric("Event Amp Scale", f"{rep.event_scale_applied:.2f}x")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        st.plotly_chart(
            plot_das_heatmap(raw_ds, ground_truth_events=raw_ds.ground_truth_events, title="Original Heatmap", height=380),
            use_container_width=True,
        )
    with col_h2:
        st.plotly_chart(
            plot_das_heatmap(deg_ds, ground_truth_events=deg_ds.ground_truth_events, title="Degraded Heatmap", height=380),
            use_container_width=True,
        )

    ch_sel = st.slider("Compare Channel Waveform", 0, max(0, raw_ds.num_channels - 1), raw_ds.num_channels // 2)
    st.plotly_chart(
        plot_waveform_comparison(raw_ds, deg_ds, ch_sel, orig_label="Original", proc_label="Degraded"),
        use_container_width=True,
    )
    st.plotly_chart(plot_channel_failure_map(deg_ds), use_container_width=True)

    eval_metrics = st.session_state.get("evaluation_metrics", {})
    results = st.session_state.get("detection_results", {})
    if eval_metrics:
        st.subheader("Detector Performance on Degraded Data")
        st.dataframe(metrics_dict_to_df(eval_metrics), use_container_width=True, hide_index=True)
        st.plotly_chart(
            plot_detector_timeline_comparison(results, deg_ds.ground_truth_events, deg_ds.duration_s),
            use_container_width=True,
        )
