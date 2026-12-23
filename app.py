"""CableSense — Main Streamlit entry point with multipage navigation."""

from __future__ import annotations

import streamlit as st

from pages import init_session_state, inject_custom_css
from pages.data_explorer import render as render_data_explorer
from pages.evaluation import render as render_evaluation
from pages.event_detection import render as render_event_detection
from pages.experiments import render as render_experiments
from pages.noise_lab import render as render_noise_lab
from pages.overview import render as render_overview
from pages.research_report import render as render_research_report
from pages.signal_processing import render as render_signal_processing


def main() -> None:
    st.set_page_config(
        page_title="CableSense — DAS Seismic Event Detection",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    init_session_state()

    nav = st.navigation(
        [
            st.Page(render_overview, title="Overview", icon="🧭", url_path="overview", default=True),
            st.Page(render_data_explorer, title="Data Explorer", icon="📊", url_path="data-explorer"),
            st.Page(render_signal_processing, title="Signal Processing Lab", icon="🎛️", url_path="signal-processing"),
            st.Page(render_event_detection, title="Event Detection", icon="🎯", url_path="event-detection"),
            st.Page(render_noise_lab, title="Noise Laboratory", icon="🧪", url_path="noise-lab"),
            st.Page(render_evaluation, title="Performance Evaluation", icon="📈", url_path="evaluation"),
            st.Page(render_experiments, title="Experiment Center", icon="🗂️", url_path="experiments"),
            st.Page(render_research_report, title="Research Report", icon="📄", url_path="research-report"),
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()
