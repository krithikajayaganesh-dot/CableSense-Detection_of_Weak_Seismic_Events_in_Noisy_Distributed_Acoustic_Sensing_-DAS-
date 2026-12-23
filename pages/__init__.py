"""Shared Streamlit session state, styling, and helper utilities for CableSense pages."""

from __future__ import annotations

from typing import Optional
import pandas as pd
import streamlit as st

import config
from core.adaptive_detector import AdaptiveDetectorConfig
from core.data_loader import load_sample_dataset
from core.energy_detector import FixedEnergyConfig
from core.models import DASDataset
from core.spatial_detector import SpatialDetectorConfig


def inject_custom_css() -> None:
    """Apply dark scientific theme and responsive mobile/tablet/desktop styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {config.THEME["bg_primary"]};
            color: {config.THEME["text_primary"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }}
        .stButton > button, .stDownloadButton > button {{
            min-height: 44px;
            border-radius: 8px;
        }}
        [data-testid="stDataFrame"] {{
            overflow-x: auto;
        }}
        .cs-card {{
            background-color: {config.THEME["bg_card"]};
            border: 1px solid {config.THEME["border"]};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 0.85rem;
                padding-right: 0.85rem;
                padding-top: 1rem;
            }}
            h1 {{
                font-size: 1.5rem !important;
            }}
            h2, h3 {{
                font-size: 1.15rem !important;
            }}
            [data-testid="column"] {{
                width: 100% !important;
                flex: 1 1 100% !important;
            }}
        }}
        .cs-badge-syn {{
            background-color: rgba(245, 158, 11, 0.18);
            color: {config.THEME["amber"]};
            border: 1px solid {config.THEME["amber"]};
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.8rem;
        }}
        .cs-badge-real {{
            background-color: rgba(16, 185, 129, 0.18);
            color: {config.THEME["green"]};
            border: 1px solid {config.THEME["green"]};
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.8rem;
        }}
        .cs-badge-deg {{
            background-color: rgba(239, 68, 68, 0.18);
            color: {config.THEME["red"]};
            border: 1px solid {config.THEME["red"]};
            padding: 2px 8px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.8rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize all CableSense session state keys safely across page switches."""
    defaults = {
        "raw_dataset": None,
        "degraded_dataset": None,
        "degradation_report": None,
        "degradation_config": None,
        "processed_dataset": None,
        "processing_config": {
            "detrend_method": config.DEFAULT_DETREND_METHOD,
            "norm_method": config.DEFAULT_NORM_METHOD,
            "apply_bandpass": True,
            "low_hz": config.DEFAULT_FILTER_LOW_HZ,
            "high_hz": config.DEFAULT_FILTER_HIGH_HZ,
            "filter_order": config.DEFAULT_FILTER_ORDER,
            "apply_wavelet": False,
            "wavelet_name": config.DEFAULT_WAVELET_NAME,
            "wavelet_level": config.DEFAULT_WAVELET_LEVEL,
            "wavelet_mode": config.DEFAULT_WAVELET_THRESHOLD_MODE,
        },
        "detection_results": {},
        "evaluation_metrics": {},
        "fixed_cfg": FixedEnergyConfig(),
        "adaptive_cfg": AdaptiveDetectorConfig(),
        "spatial_cfg": SpatialDetectorConfig(),
        "sweep_dfs": {},
        "saved_experiments": [],
        "last_experiment": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    # Load built-in synthetic sample on very first launch so the app works immediately
    if st.session_state["raw_dataset"] is None:
        st.session_state["raw_dataset"] = load_sample_dataset()


def get_active_dataset() -> DASDataset:
    """Return degraded dataset if active, else raw dataset."""
    init_session_state()
    if st.session_state["degraded_dataset"] is not None:
        return st.session_state["degraded_dataset"]
    return st.session_state["raw_dataset"]


def get_analysis_dataset() -> DASDataset:
    """Return processed dataset if available, else active (degraded or raw) dataset."""
    init_session_state()
    if st.session_state["processed_dataset"] is not None:
        return st.session_state["processed_dataset"]
    return get_active_dataset()


def set_new_raw_dataset(dataset: DASDataset) -> None:
    """Replace raw dataset and clear downstream stale outputs."""
    st.session_state["raw_dataset"] = dataset
    st.session_state["degraded_dataset"] = None
    st.session_state["degradation_report"] = None
    st.session_state["degradation_config"] = None
    st.session_state["processed_dataset"] = None
    st.session_state["detection_results"] = {}
    st.session_state["evaluation_metrics"] = {}


def render_category_badge(category: str) -> str:
    if category == "SYNTHETIC":
        return '<span class="cs-badge-syn">SYNTHETIC</span>'
    if category == "DEGRADED":
        return '<span class="cs-badge-deg">DEGRADED</span>'
    return '<span class="cs-badge-real">REAL</span>'


def metrics_dict_to_df(metrics_by_detector: dict) -> pd.DataFrame:
    if not metrics_by_detector:
        return pd.DataFrame()
    return pd.DataFrame([m.to_summary_dict() for m in metrics_by_detector.values()])
