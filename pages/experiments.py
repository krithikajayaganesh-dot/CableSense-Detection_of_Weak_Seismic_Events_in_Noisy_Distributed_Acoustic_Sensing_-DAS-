"""Page 7 — Experiment Center: Reproducible runs, comparison, and CSV/JSON export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from core.experiment_manager import (
    export_experiment_json,
    export_experiments_to_csv,
    run_single_experiment,
)
from core.noise_simulator import DegradationConfig
from pages import get_active_dataset, init_session_state


def render() -> None:
    init_session_state()
    st.title("Experiment Center")
    st.caption("Configure, execute, save, and compare reproducible CableSense experiments.")

    raw_ds = st.session_state["raw_dataset"]
    active_ds = get_active_dataset()

    with st.form("run_exp_form"):
        c1, c2 = st.columns([1.0, 2.0])
        seed = c1.number_input("Random Seed", 0, 99999, config.DEFAULT_RANDOM_SEED)
        notes = c2.text_input("Experiment Notes", value="Baseline comparison run")
        apply_deg = st.checkbox("Include Noise Lab Degradation Settings", value=st.session_state["degradation_config"] is not None)
        submitted = st.form_submit_button("Execute & Save Reproducible Experiment", type="primary")

    if submitted:
        deg_cfg = st.session_state["degradation_config"] if apply_deg else None
        if apply_deg and deg_cfg is None:
            deg_cfg = DegradationConfig(gaussian_sigma=0.4, corrupted_channel_fraction=0.1, random_seed=int(seed))
        elif deg_cfg is not None:
            deg_cfg.random_seed = int(seed)

        with st.spinner("Executing reproducible experiment..."):
            proc_ds, results, metrics, record = run_single_experiment(
                raw_dataset=raw_ds if deg_cfg is not None else active_ds,
                preprocessing_kwargs=st.session_state["processing_config"],
                degradation_cfg=deg_cfg,
                fixed_cfg=st.session_state["fixed_cfg"],
                adaptive_cfg=st.session_state["adaptive_cfg"],
                spatial_cfg=st.session_state["spatial_cfg"],
                notes=notes,
            )
            st.session_state["processed_dataset"] = proc_ds
            st.session_state["detection_results"] = results
            st.session_state["evaluation_metrics"] = metrics
            st.session_state["last_experiment"] = record
            st.session_state["saved_experiments"].append(record)
            json_path = export_experiment_json(record)
        st.success(f"Saved experiment `{record.experiment_id}` (JSON: `{json_path.name}`).")

    saved = st.session_state.get("saved_experiments", [])
    if not saved:
        st.info("No saved experiments yet. Run an experiment above or from Overview / Noise Lab.")
        return

    rows = []
    for rec in saved:
        for det_name, m in rec.metrics_by_detector.items():
            rows.append(
                {
                    "Experiment ID": rec.experiment_id,
                    "Category": rec.data_category,
                    "Seed": rec.random_seed,
                    "Detector": det_name,
                    "Precision": m.get("Precision"),
                    "Recall": m.get("Recall"),
                    "F1 Score": m.get("F1 Score"),
                    "FA / min": m.get("FA / min"),
                    "Runtime (s)": m.get("Runtime (s)"),
                    "Notes": rec.notes,
                }
            )
    exp_df = pd.DataFrame(rows)
    st.subheader("Saved Experiments Log")
    st.dataframe(exp_df, use_container_width=True, hide_index=True)

    # Compare two or more experiments
    exp_ids = [r.experiment_id for r in saved]
    if len(exp_ids) >= 2:
        st.subheader("Compare Saved Experiments")
        sel_ids = st.multiselect("Select Experiments to Compare", exp_ids, default=exp_ids[-2:])
        if sel_ids:
            comp_df = exp_df[exp_df["Experiment ID"].isin(sel_ids)]
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_ex1, col_ex2 = st.columns(2)
    csv_bytes = exp_df.to_csv(index=False).encode("utf-8")
    col_ex1.download_button(
        "Download Experiments CSV",
        data=csv_bytes,
        file_name="cablesense_experiments.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if col_ex2.button("Save CSV to exports/reports/", use_container_width=True):
        out_path = export_experiments_to_csv(saved)
        st.success(f"Exported experiments CSV to `{out_path}`.")
