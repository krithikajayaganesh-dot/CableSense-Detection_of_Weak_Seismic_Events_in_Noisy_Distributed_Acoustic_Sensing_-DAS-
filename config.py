"""Global configuration constants and defaults for CableSense."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXPORTS_DIR = BASE_DIR / "exports"
PLOTS_EXPORT_DIR = EXPORTS_DIR / "plots"
REPORTS_EXPORT_DIR = EXPORTS_DIR / "reports"

# Ensure output directories exist at import time
for _dir in (SAMPLE_DATA_DIR, PROCESSED_DATA_DIR, PLOTS_EXPORT_DIR, REPORTS_EXPORT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Default synthetic dataset parameters (optimized for student laptop)
DEFAULT_NUM_CHANNELS = 256
DEFAULT_NUM_SAMPLES = 4000
DEFAULT_SAMPLING_RATE_HZ = 100.0
DEFAULT_CHANNEL_SPACING_M = 10.0
DEFAULT_DURATION_S = DEFAULT_NUM_SAMPLES / DEFAULT_SAMPLING_RATE_HZ
DEFAULT_RANDOM_SEED = 42

# Default preprocessing parameters
DEFAULT_DETREND_METHOD = "linear"
DEFAULT_NORM_METHOD = "none"
DEFAULT_FILTER_LOW_HZ = 1.0
DEFAULT_FILTER_HIGH_HZ = 25.0
DEFAULT_FILTER_ORDER = 4
DEFAULT_WAVELET_NAME = "db4"
DEFAULT_WAVELET_LEVEL = 3
DEFAULT_WAVELET_THRESHOLD_MODE = "soft"

# Default detection parameters
DEFAULT_WINDOW_SEC = 0.4
DEFAULT_HOP_SEC = 0.05
DEFAULT_MIN_DURATION_SEC = 0.25
DEFAULT_MERGE_GAP_SEC = 0.30
DEFAULT_FIXED_THRESHOLD_MULT = 3.0
DEFAULT_ADAPTIVE_BG_WINDOW_SEC = 6.0
DEFAULT_ADAPTIVE_LAMBDA = 4.5
DEFAULT_SPATIAL_RADIUS = 4
DEFAULT_SPATIAL_MIN_SUPPORT = 0.35
DEFAULT_ONSET_TOLERANCE_SEC = 0.5

# Visualization limits to keep Plotly responsive on laptops
MAX_HEATMAP_CHANNELS = 256
MAX_HEATMAP_SAMPLES = 1500
MAX_WAVEFORM_SAMPLES = 8000

# UI Color palette (dark scientific theme)
THEME = {
    "bg_primary": "#0B1120",
    "bg_secondary": "#111A2E",
    "bg_card": "#16223B",
    "border": "#243554",
    "text_primary": "#E2E8F0",
    "text_secondary": "#94A3B8",
    "cyan": "#06B6D4",
    "blue": "#3B82F6",
    "violet": "#8B5CF6",
    "green": "#10B981",
    "amber": "#F59E0B",
    "red": "#EF4444",
}
