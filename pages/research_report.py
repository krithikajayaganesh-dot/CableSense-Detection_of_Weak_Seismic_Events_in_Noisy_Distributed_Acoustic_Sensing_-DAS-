"""Page 8 — Research Report: Exportable Markdown report and detection CSVs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import pandas as pd
import streamlit as st

import config
from pages import get_active_dataset, init_session_state, metrics_dict_to_df


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert DataFrame to GitHub-flavored Markdown without requiring tabulate."""
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _build_markdown_report(
    ds,
    pp_cfg: dict,
    eval_metrics: dict,
    detection_results: dict,
    last_exp,
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# CableSense Experimental Research Report",
        "",
        f"**Generated:** {now_str}",
        f"**Dataset Source:** {ds.source_name}",
        f"**Data Category:** `{ds.data_category}`",
        "",
        "> **Scientific Integrity Statement:** This report documents automated software experiments "
        "on the labeled dataset category above. Synthetic or artificially degraded results do not "
        "constitute proof of field earthquake performance or patentability, and CableSense is not "
        "an operational earthquake prediction or early-warning system.",
        "",
        "## 1. Dataset Characteristics",
        f"- Channels: {ds.num_channels}",
        f"- Samples per channel: {ds.num_samples}",
        f"- Sampling rate: {ds.sampling_rate_hz:.2f} Hz",
        f"- Duration: {ds.duration_s:.2f} s",
        f"- Channel spacing: {ds.channel_spacing_m if ds.channel_spacing_m is not None else 'Unknown'} m",
        f"- Ground-truth events available: {len(ds.ground_truth_events)}",
        "",
        "## 2. Signal Processing Configuration",
        "```json",
        json.dumps(pp_cfg, indent=2),
        "```",
        "",
        "## 3. Detector Configurations",
    ]
    if last_exp is not None:
        lines += ["```json", json.dumps(last_exp.detector_configs, indent=2), "```", ""]
    else:
        lines.append("Default detector configurations active (run an experiment for exact snapshot).\n")

    lines.append("## 4. Quantitative Comparison Results")
    if eval_metrics:
        df = metrics_dict_to_df(eval_metrics)
        lines.append(_df_to_markdown(df))
        lines.append("")
    else:
        lines.append("_No detector comparison has been executed yet._\n")

    lines.append("## 5. Detected Events Summary")
    for det_name, res in detection_results.items():
        lines.append(f"### {det_name} ({len(res.events)} events, runtime {res.runtime_s:.4f} s)")
        if res.events:
            ev_df = pd.DataFrame([e.to_dict() for e in res.events])
            lines.append(_df_to_markdown(ev_df))
        else:
            lines.append("_No events detected._")
        lines.append("")

    lines += [
        "## 6. Methodological Limitations",
        "- Zero-phase Butterworth filtering (`sosfiltfilt`) is an offline non-causal operation.",
        "- Spatial coherence rejects isolated single-channel spikes, but coherent non-seismic sources "
        "(e.g., road traffic or surface machinery) can still produce multi-channel spatial support.",
        "- Synthetic waveforms use a simplified linear moveout propagation model and do not capture full "
        "3D elastic wavefields, scattering, or site amplification.",
        "- Confidence scores are relative algorithmic scores, not calibrated detection probabilities.",
    ]
    return "\n".join(lines)


def render() -> None:
    init_session_state()
    st.title("Research Report & Reproducible Exports")

    ds = get_active_dataset()
    pp_cfg = st.session_state.get("processing_config", {})
    eval_metrics = st.session_state.get("evaluation_metrics", {})
    detection_results = st.session_state.get("detection_results", {})
    last_exp = st.session_state.get("last_experiment")

    report_md = _build_markdown_report(ds, pp_cfg, eval_metrics, detection_results, last_exp)

    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Download Report (Markdown)",
        data=report_md.encode("utf-8"),
        file_name="cablesense_research_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

    all_events = []
    for res in detection_results.values():
        for ev in res.events:
            all_events.append(ev.to_dict())
    events_csv = pd.DataFrame(all_events).to_csv(index=False).encode("utf-8")
    c2.download_button(
        "Download Detections CSV",
        data=events_csv,
        file_name="cablesense_detections.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=len(all_events) == 0,
    )

    if c3.button("Save Report to exports/reports/", type="primary", use_container_width=True):
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_md = config.REPORTS_EXPORT_DIR / f"cablesense_report_{ts}.md"
        out_md.write_text(report_md, encoding="utf-8")
        if all_events:
            out_csv = config.REPORTS_EXPORT_DIR / f"cablesense_detections_{ts}.csv"
            pd.DataFrame(all_events).to_csv(out_csv, index=False)
        st.success(f"Saved report to `{out_md}`.")

    st.divider()
    st.markdown(report_md)
