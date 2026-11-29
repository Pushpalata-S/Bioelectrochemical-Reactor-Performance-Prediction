"""Configuration constants, color palettes, and benchmark reference data."""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ELEC_DATA_PATH = DATA_DIR / "CSV for elec.csv"
WW_DATA_PATH = DATA_DIR / "CSV for waste water.csv"
DOCS_DIR = BASE_DIR / "docs"

# Feature definitions matching 4-feature ML pipelines
CAT_FEATURES = ["Wastewater_Type", "MFC_Configuration"]
NUM_FEATURES = ["Initial_COD_mg_L", "HRT_h"]
LOG10_COLS = ["Initial_COD_mg_L", "HRT_h"]
ALL_4_FEATURES = ["Wastewater_Type", "MFC_Configuration", "Initial_COD_mg_L", "HRT_h"]
EXTRA_FEATURES = ["pH", "Temperature_C", "External_Resistance_Ohm", "Reactor_Volume_L"]

TARGET_ELEC = "Actual_power_density_mW_m2"
TARGET_WW = "Actual_COD_removal_pct"

# Physical Bounds
ELEC_LOG_MIN = -1.5
ELEC_LOG_MAX = 4.5
ELEC_VAL_MIN = 10 ** ELEC_LOG_MIN   # ~0.0316 mW/m2
ELEC_VAL_MAX = 10 ** ELEC_LOG_MAX   # 31622.77 mW/m2

WW_MIN_PCT = 0.0
WW_MAX_PCT = 100.0

# Scientific Color Palette
COLORS = {
    "navy_dark": "#0A192F",
    "navy_card": "#1E293B",
    "navy_border": "#334155",
    "teal_primary": "#0D9488",
    "teal_light": "#14B8A6",
    "teal_bright": "#2DD4BF",
    "teal_glow": "rgba(20, 184, 166, 0.15)",
    "slate_bg": "#F8FAFC",
    "slate_light": "#F1F5F9",
    "slate_border": "#E2E8F0",
    "slate_text": "#64748B",
    "text_dark": "#0F172A",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "green": "#10B981",
    "blue": "#3B82F6",
}

# Empirical Benchmark Results for Electricity Generation (4 Features, Study-Grouped CV)
ELEC_BENCHMARK_DATA = [
    {"Rank": 1, "Model": "Random Forest", "R2_mean": 0.169, "R2_sd": 0.107, "RMSE_mean": 0.952, "MAE_mean": 0.735, "Status": "Recommended / Best ML"},
    {"Rank": 2, "Model": "Gradient Boosting", "R2_mean": 0.124, "R2_sd": 0.122, "RMSE_mean": 0.977, "MAE_mean": 0.739, "Status": "Runner-up"},
    {"Rank": 3, "Model": "ElasticNet", "R2_mean": 0.123, "R2_sd": 0.114, "RMSE_mean": 0.978, "MAE_mean": 0.784, "Status": "Linear Regularized"},
    {"Rank": 4, "Model": "Ridge", "R2_mean": 0.105, "R2_sd": 0.141, "RMSE_mean": 0.988, "MAE_mean": 0.771, "Status": "L2 Regularized"},
    {"Rank": 5, "Model": "Extra Trees", "R2_mean": 0.025, "R2_sd": 0.177, "RMSE_mean": 1.030, "MAE_mean": 0.774, "Status": "High Variance"},
    {"Rank": 6, "Model": "Baseline (mean)", "R2_mean": -0.071, "R2_sd": 0.038, "RMSE_mean": 1.083, "MAE_mean": 0.938, "Status": "Naive Mean"},
    {"Rank": 7, "Model": "SVR (RBF)", "R2_mean": -0.096, "R2_sd": 0.129, "RMSE_mean": 1.094, "MAE_mean": 0.892, "Status": "Kernel Clipped"},
    {"Rank": 8, "Model": "Gaussian Process", "R2_mean": -0.102, "R2_sd": 0.081, "RMSE_mean": 1.098, "MAE_mean": 0.922, "Status": "Kernel Scaling"},
    {"Rank": 9, "Model": "KNN", "R2_mean": -0.191, "R2_sd": 0.156, "RMSE_mean": 1.140, "MAE_mean": 0.914, "Status": "Distance Collapsed"},
]

# Empirical Benchmark Results for Wastewater Treatment (4 Features, Study-Grouped CV)
WW_BENCHMARK_DATA = [
    {"Rank": 1, "Model": "Baseline (mean)", "R2_mean": -0.052, "R2_sd": 0.041, "RMSE_mean": 18.479, "MAE_mean": 13.494, "Within_10pts_pct": 48.55, "Status": "Undefeated Baseline"},
    {"Rank": 2, "Model": "Gaussian Process", "R2_mean": -0.095, "R2_sd": 0.057, "RMSE_mean": 18.852, "MAE_mean": 14.100, "Within_10pts_pct": 46.73, "Status": "Best ML Model (Shrinks to Mean)"},
    {"Rank": 3, "Model": "SVR (RBF)", "R2_mean": -0.123, "R2_sd": 0.094, "RMSE_mean": 19.087, "MAE_mean": 13.925, "Within_10pts_pct": 48.91, "Status": "Smooth Nonlinear Fit"},
    {"Rank": 4, "Model": "KNN", "R2_mean": -0.163, "R2_sd": 0.173, "RMSE_mean": 19.383, "MAE_mean": 14.781, "Within_10pts_pct": 45.64, "Status": "Distance Weighted"},
    {"Rank": 5, "Model": "Ridge", "R2_mean": -0.214, "R2_sd": 0.119, "RMSE_mean": 19.838, "MAE_mean": 14.951, "Within_10pts_pct": 40.91, "Status": "L2 Regularized"},
    {"Rank": 6, "Model": "ElasticNet", "R2_mean": -0.217, "R2_sd": 0.112, "RMSE_mean": 19.859, "MAE_mean": 15.442, "Within_10pts_pct": 38.36, "Status": "Sparse Fit"},
    {"Rank": 7, "Model": "Random Forest", "R2_mean": -0.249, "R2_sd": 0.104, "RMSE_mean": 20.126, "MAE_mean": 15.758, "Within_10pts_pct": 37.27, "Status": "High Variance on Unseen"},
    {"Rank": 8, "Model": "Gradient Boosting", "R2_mean": -0.338, "R2_sd": 0.134, "RMSE_mean": 20.821, "MAE_mean": 16.106, "Within_10pts_pct": 37.45, "Status": "Overfitting Small N"},
    {"Rank": 9, "Model": "Extra Trees", "R2_mean": -0.530, "R2_sd": 0.296, "RMSE_mean": 22.194, "MAE_mean": 17.466, "Within_10pts_pct": 33.64, "Status": "Worst Performer"},
]

# Permutation Feature Importance Data (Mean increase in RMSE)
ELEC_FEATURE_IMPORTANCE = [
    {"Feature": "MFC_Configuration", "Importance": 0.310, "SD": 0.046, "Unit": "log10 units"},
    {"Feature": "Cathode_Material", "Importance": 0.201, "SD": 0.045, "Unit": "log10 units"},
    {"Feature": "Wastewater_Type", "Importance": 0.119, "SD": 0.026, "Unit": "log10 units"},
    {"Feature": "Anode_Material", "Importance": 0.117, "SD": 0.034, "Unit": "log10 units"},
    {"Feature": "Initial_COD_mg_L", "Importance": 0.050, "SD": 0.012, "Unit": "log10 units"},
    {"Feature": "HRT_h", "Importance": 0.011, "SD": 0.004, "Unit": "log10 units"},
]

WW_FEATURE_IMPORTANCE = [
    {"Feature": "MFC_Configuration", "Importance": 5.900, "SD": 0.489, "Unit": "% pts"},
    {"Feature": "Cathode_Material", "Importance": 5.655, "SD": 0.635, "Unit": "% pts"},
    {"Feature": "Initial_COD_mg_L", "Importance": 5.523, "SD": 0.429, "Unit": "% pts"},
    {"Feature": "Anode_Material", "Importance": 5.215, "SD": 0.717, "Unit": "% pts"},
    {"Feature": "Wastewater_Type", "Importance": 5.160, "SD": 0.723, "Unit": "% pts"},
    {"Feature": "HRT_h", "Importance": 4.974, "SD": 0.492, "Unit": "% pts"},
]

# Data Leakage Comparison Data (Grouped CV vs Random CV)
LEAKAGE_COMPARISON_DATA = [
    {"Task": "Electricity", "Model": "Random Forest", "Grouped_R2": 0.049, "Random_R2": 0.133, "Delta_R2": 0.084, "Impact": "+171% Artificial Boost"},
    {"Task": "Electricity", "Model": "ElasticNet", "Grouped_R2": 0.044, "Random_R2": 0.117, "Delta_R2": 0.073, "Impact": "+166% Artificial Boost"},
    {"Task": "Electricity", "Model": "XGBoost", "Grouped_R2": -0.045, "Random_R2": 0.117, "Delta_R2": 0.162, "Impact": "Negative to Positive Flip!"},
    {"Task": "Wastewater", "Model": "Gaussian Process", "Grouped_R2": -0.091, "Random_R2": 0.007, "Delta_R2": 0.098, "Impact": "Beats Baseline under Leakage"},
    {"Task": "Wastewater", "Model": "Ridge", "Grouped_R2": -0.206, "Random_R2": -0.038, "Delta_R2": 0.168, "Impact": "Major Artificial Shrinkage Gain"},
]

# High Missingness Feature Impact Comparison (--all_features test)
ALL_FEATURES_IMPACT_DATA = [
    {"Task": "Electricity", "Model": "ElasticNet", "Features_6_R2": 0.044, "Features_10_R2": -0.215, "Drop": "-0.259 (Severe Degradation)"},
    {"Task": "Electricity", "Model": "Ridge", "Features_6_R2": -0.018, "Features_10_R2": -0.403, "Drop": "-0.385 (Severe Degradation)"},
    {"Task": "Wastewater", "Model": "Extra Trees", "Features_6_R2": -0.491, "Features_10_R2": -0.550, "Drop": "-0.059 (Worsened Error)"},
    {"Task": "Wastewater", "Model": "Baseline Mean", "Features_6_R2": -0.056, "Features_10_R2": -0.056, "Drop": "Rank 1 Undefeated"},
]

# Default Custom CSS for Scientific Aesthetic
CUSTOM_CSS = """
<style>
/* Base typography and clean layout */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0F172A;
}

/* Header style */
.stAppHeader {
    background-color: transparent;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0A192F;
    border-right: 1px solid #1E293B;
}

[data-testid="stSidebar"] .stMarkdown, 
[data-testid="stSidebar"] p, 
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #1E293B;
}

/* Form container styling */
[data-testid="stForm"] {
    background-color: #FAFAFA;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 1.5rem;
}

/* Input elements */
.stSelectbox > div > div, .stNumberInput > div > div > input {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    color: #0F172A !important;
    font-size: 0.9rem !important;
}

.stSelectbox > div > div:focus-within, .stNumberInput > div > div > input:focus {
    border-color: #0D9488 !important;
    box-shadow: 0 0 0 1px #0D9488 !important;
}

/* Button styling */
div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
    background-color: #0D9488 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.65rem 1.25rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    transition: background-color 0.15s ease-in-out !important;
    width: 100% !important;
}

div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover {
    background-color: #0F766E !important;
}

/* Result box component */
.sci-result-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0D9488;
    border-radius: 8px;
    padding: 1.25rem 1.5rem;
    margin: 1.25rem 0;
}

.metric-label {
    font-size: 0.825rem;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.25rem;
}

.metric-value {
    font-size: 2.25rem;
    font-weight: 700;
    line-height: 1.2;
    color: #0D9488;
}

.metric-unit {
    font-size: 1.2rem;
    font-weight: 500;
    color: #475569;
    margin-left: 0.25rem;
}

.metric-meta {
    font-size: 0.85rem;
    color: #64748B;
    margin-top: 0.5rem;
}

/* Limitation & Warning callout */
.sci-notice {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #64748B;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-top: 0.75rem;
    color: #475569;
    font-size: 0.825rem;
    line-height: 1.45;
}

.sci-notice strong {
    color: #1E293B;
}

/* Scientific explanation section */
.sci-explanation {
    background: #FFFFFF;
    border-top: 1px solid #E2E8F0;
    padding-top: 1.25rem;
    margin-top: 1.75rem;
    color: #475569;
    font-size: 0.875rem;
    line-height: 1.55;
}

.sci-explanation h4 {
    color: #0A192F;
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
</style>
"""
