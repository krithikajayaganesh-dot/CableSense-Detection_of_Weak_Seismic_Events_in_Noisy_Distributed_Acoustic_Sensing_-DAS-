"""Page 6 — Performance Evaluation: Quantitative metrics and stress-test sweep curves."""

from __future__ import annotations

import streamlit as st

import config
from core.experiment_manager import run_parameter_sweep
from core.metrics import evaluate_detector_suite
from core.noise_simulator import DegradationConfig
from pages import get_analysis_dataset, init_session_state, metrics_dict_to_df
from visualization.evaluation_plots import plot_metrics_bar_chart, plot_sweep_curve


def render() -> None:
    init_session_state()
    st.title("Quantitative Performance Evaluation")
    ds = get_analysis_dataset()
    raw_ds = st.session_state["raw_dataset"]

    if not ds.ground_truth_events:
        st.warning(
            "The active dataset has **no ground-truth event annotations** (`REAL` recordings without labels). "
            "Supervised Precision, Recall, F1, and timing error cannot be computed without ground truth; "
            "CableSense never fabricates ground-truth labels."
        )

    col_e1, col_e2 = st.columns([1.0, 1.5])
    onset_tol = col_e1.slider("Onset Matching Tolerance (s)", 0.1, 2.0, config.DEFAULT_ONSET_TOLERANCE_SEC, 0.1)
    if col_e2.button("Re-evaluate Current Detections", type="primary"):
        results = st.session_state.get("detection_results", {})
        if not results:
            st.warning("No detections found yet. Run detectors on the Event Detection or Overview page first.")
        else:
            st.session_state["evaluation_metrics"] = evaluate_detector_suite(
                results,
                ds.ground_truth_events,
                ds.duration_s,
                onset_tolerance_s=float(onset_tol),
            )

    eval_metrics = st.session_state.get("evaluation_metrics", {})
    if eval_metrics:
        st.subheader("Current Run — Detector Comparison")
        st.dataframe(metrics_dict_to_df(eval_metrics), use_container_width=True, hide_index=True)
        if ds.ground_truth_events:
            st.plotly_chart(plot_metrics_bar_chart(eval_metrics), use_container_width=True)
    else:
        st.info("Run detectors first to see Precision, Recall, F1, false alarms/min, onset timing error, and runtime.")

    st.divider()
    st.subheader("Controlled Stress-Test Sweep Experiments")
    st.caption(
        "Executes all three detectors across increasing degradation levels on the laptop in real time "
        "(zero hardcoded curves)."
    )

    if not raw_ds.ground_truth_events:
        st.info("Load or generate a labeled dataset (e.g., Synthetic DAS) to run supervised stress-test sweeps.")
        return

    sweep_options = {
        "Noise Intensity (Gaussian σ)": ("gaussian_sigma", [0.0, 0.3, 0.6, 1.0, 1.4, 1.8], "Added Gaussian Noise σ"),
        "Corrupted Channel Fraction": ("corrupted_channel_fraction", [0.0, 0.05, 0.15, 0.25, 0.35], "Corrupted Channel Fraction"),
        "Missing Data Fraction": ("random_missing_fraction", [0.0, 0.05, 0.10, 0.20, 0.30], "Random Missing Sample Fraction"),
        "Weak-Event Challenge (Amplitude Scale)": ("event_amplitude_scale", [1.0, 0.75, 0.55, 0.40, 0.25], "Event Amplitude Scale"),
    }
    sweep_label = st.selectbox("Select Stress-Test Sweep", list(sweep_options.keys()))
    param_name, values, x_label = sweep_options[sweep_label]

    if st.button("Run Selected Stress-Test Sweep", type="primary"):
        with st.spinner(f"Running {len(values)} degradation levels x 3 detectors..."):
            df_sweep = run_parameter_sweep(
                raw_dataset=raw_ds,
                sweep_param=param_name,
                values=values,
                base_degradation=DegradationConfig(random_seed=config.DEFAULT_RANDOM_SEED),
                preprocessing_kwargs=st.session_state["processing_config"],
                fixed_cfg=st.session_state["fixed_cfg"],
                adaptive_cfg=st.session_state["adaptive_cfg"],
                spatial_cfg=st.session_state["spatial_cfg"],
                onset_tolerance_s=float(onset_tol),
            )
            st.session_state["sweep_dfs"][sweep_label] = df_sweep
        st.success(f"Completed sweep: {sweep_label}")

    df_saved = st.session_state["sweep_dfs"].get(sweep_label)
    if df_saved is not None and not df_saved.empty:
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            st.plotly_chart(
                plot_sweep_curve(df_saved, "F1 Score", x_label, f"{sweep_label} vs F1 Score"),
                use_container_width=True,
            )
        with c_p2:
            st.plotly_chart(
                plot_sweep_curve(df_saved, "Recall", x_label, f"{sweep_label} vs Recall"),
                use_container_width=True,
            )
        with st.expander("Sweep Raw Experimental Data"):
            st.dataframe(df_saved, use_container_width=True, hide_index=True)
