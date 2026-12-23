"""Page 4 — Event Detection: Configure and compare Detectors A, B, and C."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from core.adaptive_detector import AdaptiveDetectorConfig, run_adaptive_detector
from core.energy_detector import FixedEnergyConfig, run_fixed_energy_detector
from core.experiment_manager import run_all_detectors
from core.metrics import evaluate_detector_suite
from core.ml_detector import DSPClassifierConfig, run_ml_detector, train_dsp_classifier
from core.spatial_detector import SpatialDetectorConfig, run_spatial_detector
from pages import get_analysis_dataset, init_session_state, render_category_badge
from visualization.comparison_plots import plot_detector_timeline_comparison, plot_spatial_support_map
from visualization.heatmap import plot_das_heatmap
from visualization.waveform_plots import (
    plot_energy_and_threshold,
    plot_multichannel_wiggle,
    plot_single_waveform,
)


def render() -> None:
    init_session_state()
    st.title("Event Detection & Spatial Coherence Analysis")

    ds = get_analysis_dataset()
    st.markdown(
        f"**Input Data:** `{ds.source_name}` &nbsp; {render_category_badge(ds.data_category)}",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Detector Selection & Parameters")
        primary_choice = st.selectbox(
            "Primary Detector to Display",
            ["Adaptive + Spatial", "Adaptive Threshold", "Fixed Threshold", "DSP-ML Classifier"],
        )
        win_sec = st.slider("ST-Energy Window (s)", 0.1, 2.0, config.DEFAULT_WINDOW_SEC, 0.05)
        hop_sec = st.slider("Hop Size (s)", 0.02, 0.5, config.DEFAULT_HOP_SEC, 0.01)
        min_dur = st.slider("Min Event Duration (s)", 0.1, 2.0, config.DEFAULT_MIN_DURATION_SEC, 0.05)
        merge_gap = st.slider("Merge Gap (s)", 0.05, 1.5, config.DEFAULT_MERGE_GAP_SEC, 0.05)

        st.subheader("Detector A — Fixed Threshold")
        fixed_mult = st.slider("Fixed Multiplier", 1.0, 10.0, config.DEFAULT_FIXED_THRESHOLD_MULT, 0.25)

        st.subheader("Detector B — Adaptive MAD")
        bg_win = st.slider("Background Window (s)", 2.0, 15.0, config.DEFAULT_ADAPTIVE_BG_WINDOW_SEC, 0.5)
        adapt_lam = st.slider("Adaptive λ", 1.5, 10.0, config.DEFAULT_ADAPTIVE_LAMBDA, 0.25)

        st.subheader("Detector C — Spatial Coherence")
        sp_lam = st.slider("Spatial Detector λ", 1.5, 9.0, 3.8, 0.2)
        sp_rad = st.slider("Neighborhood Radius (ch)", 1, 16, config.DEFAULT_SPATIAL_RADIUS)
        sp_supp = st.slider("Min Spatial Support", 0.1, 0.9, config.DEFAULT_SPATIAL_MIN_SUPPORT, 0.05)
        sp_min_ch = st.slider("Min Supporting Channels", 1, 15, 3)
        use_xcorr = st.checkbox("Enable Lag-Tolerant XCorr Check", value=False)

        st.subheader("Detector D — DSP-ML Classifier")
        ml_type = st.selectbox("Model", ["random_forest", "logistic"])
        ml_thr = st.slider("Probability Threshold", 0.3, 0.9, 0.55, 0.05)

    fixed_cfg = FixedEnergyConfig(
        window_sec=win_sec, hop_sec=hop_sec, threshold_multiplier=fixed_mult,
        min_duration_sec=min_dur, merge_gap_sec=merge_gap,
    )
    adaptive_cfg = AdaptiveDetectorConfig(
        window_sec=win_sec, hop_sec=hop_sec, background_window_sec=bg_win,
        sensitivity_lambda=adapt_lam, min_duration_sec=min_dur, merge_gap_sec=merge_gap,
    )
    spatial_cfg = SpatialDetectorConfig(
        window_sec=win_sec, hop_sec=hop_sec, background_window_sec=bg_win,
        sensitivity_lambda=sp_lam, spatial_radius=sp_rad, min_spatial_support=sp_supp,
        min_supporting_channels=sp_min_ch, use_xcorr_coherence=use_xcorr,
        min_duration_sec=min_dur, merge_gap_sec=merge_gap,
    )
    st.session_state["fixed_cfg"] = fixed_cfg
    st.session_state["adaptive_cfg"] = adaptive_cfg
    st.session_state["spatial_cfg"] = spatial_cfg

    col_r1, col_r2, col_r3 = st.columns(3)
    run_one = col_r1.button("Run Selected Detector", use_container_width=True)
    run_all = col_r2.button("Run & Compare All 3 Detectors", type="primary", use_container_width=True)
    run_ml_btn = col_r3.button("Train & Run DSP-ML (D)", use_container_width=True)

    if run_ml_btn:
        from core.synthetic_generator import SyntheticConfig, generate_synthetic_das
        ml_cfg = DSPClassifierConfig(
            window_sec=win_sec,
            hop_sec=hop_sec,
            background_window_sec=bg_win,
            spatial_radius=sp_rad,
            model_type=ml_type,
            prob_threshold=ml_thr,
            min_duration_sec=min_dur,
            merge_gap_sec=merge_gap,
            min_supporting_channels=sp_min_ch,
        )
        with st.spinner("Training DSP-feature classifier on labeled DAS data and running inference..."):
            train_ds = ds if ds.ground_truth_events else generate_synthetic_das(
                SyntheticConfig(num_channels=64, duration_s=20.0, random_seed=config.DEFAULT_RANDOM_SEED)
            )
            trained = train_dsp_classifier([train_ds], ml_cfg)
            ml_res = run_ml_detector(ds, trained, ml_cfg)
            results = dict(st.session_state.get("detection_results", {}))
            results["DSP-ML Classifier"] = ml_res
            st.session_state["detection_results"] = results
            st.session_state["dsp_ml_model"] = trained
            st.session_state["evaluation_metrics"] = evaluate_detector_suite(
                results, ds.ground_truth_events, ds.duration_s
            )
        st.success(
            f"DSP-ML Classifier ({ml_type}) trained (ROC-AUC={trained.train_roc_auc:.3f}) "
            f"and detected {len(ml_res.events)} event(s)."
        )

    if run_one:
        with st.spinner(f"Running {primary_choice}..."):
            if primary_choice == "Fixed Threshold":
                res = run_fixed_energy_detector(ds, fixed_cfg)
            elif primary_choice == "Adaptive Threshold":
                res = run_adaptive_detector(ds, adaptive_cfg)
            else:
                res = run_spatial_detector(ds, spatial_cfg)
            results = dict(st.session_state.get("detection_results", {}))
            results[primary_choice] = res
            st.session_state["detection_results"] = results
            st.session_state["evaluation_metrics"] = evaluate_detector_suite(
                results, ds.ground_truth_events, ds.duration_s
            )

    if run_all:
        with st.spinner("Running Fixed, Adaptive, and Adaptive + Spatial detectors..."):
            results = run_all_detectors(ds, fixed_cfg, adaptive_cfg, spatial_cfg)
            st.session_state["detection_results"] = results
            st.session_state["evaluation_metrics"] = evaluate_detector_suite(
                results, ds.ground_truth_events, ds.duration_s
            )

    results = st.session_state.get("detection_results", {})
    if not results:
        st.info("Click **Run & Compare All 3 Detectors** to execute detection on the current dataset.")
        return

    active_res = results.get(primary_choice) or next(iter(results.values()))
    st.caption(
        "Note: Confidence scores are relative algorithmic scores (not calibrated probabilities), "
        "and spatial coherence does not uniquely distinguish seismic waves from coherent traffic."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Displayed Detector", active_res.detector_name)
    m2.metric("Detected Events", len(active_res.events))
    m3.metric("Runtime", f"{active_res.runtime_s * 1000:.1f} ms")
    m4.metric("Ground-Truth Events", len(ds.ground_truth_events) if ds.ground_truth_events else "None")

    st.plotly_chart(
        plot_das_heatmap(
            ds,
            detected_events=active_res.events,
            ground_truth_events=ds.ground_truth_events,
            title=f"Detections Overlay ({active_res.detector_name})",
        ),
        use_container_width=True,
    )

    st.plotly_chart(
        plot_detector_timeline_comparison(results, ds.ground_truth_events, ds.duration_s),
        use_container_width=True,
    )

    st.subheader(f"Detected Events Table — {active_res.detector_name}")
    if active_res.events:
        ev_df = pd.DataFrame([e.to_dict() for e in active_res.events])
        st.dataframe(ev_df, use_container_width=True, hide_index=True)

        ev_labels = [
            f"{e.event_id} ({e.onset_time_s:.2f}–{e.end_time_s:.2f}s, peak ch={e.peak_channel})"
            for e in active_res.events
        ]
        sel_idx = st.selectbox("Inspect Detected Event", range(len(ev_labels)), format_func=lambda i: ev_labels[i])
        chosen_ev = active_res.events[sel_idx]
        pad_t = (max(0.0, chosen_ev.onset_time_s - 1.5), min(ds.duration_s, chosen_ev.end_time_s + 1.5))

        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.plotly_chart(
                plot_single_waveform(
                    ds,
                    chosen_ev.peak_channel,
                    time_range=pad_t,
                    detected_events=[chosen_ev],
                    ground_truth_events=ds.ground_truth_events,
                    title=f"Event {chosen_ev.event_id} — Peak Channel {chosen_ev.peak_channel}",
                ),
                use_container_width=True,
            )
            st.plotly_chart(
                plot_energy_and_threshold(
                    active_res.frame_times_s,
                    active_res.energy,
                    active_res.threshold,
                    active_res.detection_mask,
                    chosen_ev.peak_channel,
                    active_res.detector_name,
                ),
                use_container_width=True,
            )
        with col_w2:
            st.plotly_chart(
                plot_multichannel_wiggle(ds, chosen_ev.peak_channel, radius=6, time_range=pad_t),
                use_container_width=True,
            )
            if active_res.spatial_support is not None:
                st.plotly_chart(plot_spatial_support_map(active_res), use_container_width=True)
    else:
        st.warning("No events detected with current threshold parameters.")
        inspect_ch = st.slider("Inspect Channel Energy vs Threshold", 0, max(0, ds.num_channels - 1), ds.num_channels // 2)
        st.plotly_chart(
            plot_energy_and_threshold(
                active_res.frame_times_s,
                active_res.energy,
                active_res.threshold,
                active_res.detection_mask,
                inspect_ch,
                active_res.detector_name,
            ),
            use_container_width=True,
        )
