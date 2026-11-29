"""Current prediction model for the Electricity Generation page.

No published study in the curated 67-row literature dataset recorded cell current (or operating cell voltage),
making it impossible to train a current model on literature data alone. The literature-calibrated synthetic Mode 1
dataset (data/synthetic/MFC_Mode1_Electricity_Generation.csv) provides complete physicochemical records including
current density (Current_Density_A_m2) as well as influent pH, external electrical load (External_Resistance_Ohm),
and projected electrode dimensions (Anode_Area_cm2).

This model predicts current density (j in A/m²) using:
- Categorical: Substrate_Type (mapped from Wastewater_Type), MFC_Configuration
- Log-transformed continuous: Initial_COD_mg_L, HRT_h, External_Resistance_Ohm, Anode_Area_cm2
- Continuous (linear standardized): pH Value

Current is then computed via:
    I (mA) = j (A/m²) * Anode_Area (cm²) * 1e-4 (m²/cm²) * 1000 (mA/A)
           = j * Anode_Area_cm2 * 0.1
And operating cell voltage across load:
    V_cell (mV) = I (mA) * R_ext (Ω)
"""
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SYN_PATH = Path("data") / "synthetic" / "MFC_Mode1_Electricity_Generation.csv"
LOG_NUM = ["Initial_COD_mg_L", "HRT_h", "External_Resistance_Ohm", "Anode_Area_cm2"]
LINEAR_NUM = ["pH"]
NUM = LOG_NUM + LINEAR_NUM
CAT = ["Substrate_Type", "MFC_Configuration"]

# Mapping literature category labels to synthetic dataset categories
WASTEWATER_MAP = {
    "Domestic wastewater": "Domestic wastewater",
    "Municipal wastewater": "Domestic wastewater",
    "Sewage (raw)": "Domestic wastewater",
    "Synthetic wastewater": "Synthetic wastewater",
    "Brewery wastewater": "Brewery wastewater",
    "Malt wastewater": "Brewery wastewater",
    "Swine wastewater": "Swine wastewater",
    "Dairy wastewater": "Dairy wastewater",
    "Landfill leachate": "Landfill leachate",
    "Kitchen-waste digestate": "Food processing wastewater",
    "Slaughterhouse wastewater": "Food processing wastewater",
    "Vegetable-oil industry wastewater": "Food processing wastewater",
}

CONFIG_MAP = {
    "Single-chamber": "Single-chamber air-cathode",
    "Dual-chamber": "Dual-chamber",
    "Tubular": "Tubular",
    "Stacked": "Stacked air-cathode",
}


def _pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("log_num", Pipeline([("log", FunctionTransformer(np.log10)), ("sc", StandardScaler())]), LOG_NUM),
        ("lin_num", StandardScaler(), LINEAR_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
    return Pipeline([("prep", pre), ("model", rf)])


@st.cache_resource(show_spinner=False)
def get_current_model():
    """Train on synthetic Mode 1 data and return (model, cv_r2, input ranges)."""
    df = pd.read_csv(SYN_PATH)
    X = df[CAT + NUM]
    y = np.log10(df["Current_Density_A_m2"])
    
    model = _pipeline()
    cv_scores = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    cv_r2 = float(cv_scores.mean())
    model.fit(X, y)
    
    ranges = {c: (float(df[c].min()), float(df[c].max())) for c in NUM}
    return model, cv_r2, ranges


def predict_current_single(
    wastewater_type: str,
    configuration: str,
    initial_cod: float,
    hrt: float,
    external_resistance: float,
    anode_area_cm2: float,
    ph: float = 7.0,
) -> Dict[str, Optional[Union[float, str, list, dict]]]:
    """Predict electrical current (mA) and current density (A/m²) for specified parameters."""
    sub = WASTEWATER_MAP.get(wastewater_type)
    cfg = CONFIG_MAP.get(configuration)
    
    if sub is None or cfg is None:
        missing = wastewater_type if sub is None else configuration
        return {
            "status": "Not covered",
            "message": f"'{missing}' is not part of the synthetic Mode 1 dataset, so current is not predicted for it.",
        }

    model, cv_r2, ranges = get_current_model()
    row = pd.DataFrame([{
        "Substrate_Type": sub,
        "MFC_Configuration": cfg,
        "Initial_COD_mg_L": initial_cod,
        "HRT_h": hrt,
        "pH": ph,
        "External_Resistance_Ohm": external_resistance,
        "Anode_Area_cm2": anode_area_cm2,
    }])
    
    j = float(10 ** model.predict(row)[0])  # A/m²
    current_mA = j * anode_area_cm2 * 0.1   # A/m² * cm² * 1e-4 m²/cm² * 1000 mA/A = mA
    
    outside = [
        c for c, v in (
            ("External_Resistance_Ohm", external_resistance),
            ("Anode_Area_cm2", anode_area_cm2),
            ("Initial_COD_mg_L", initial_cod),
            ("HRT_h", hrt),
            ("pH", ph),
        )
        if not ranges[c][0] <= v <= ranges[c][1]
    ]

    return {
        "status": "OK",
        "current_mA": round(current_mA, 3),
        "current_density_A_m2": round(j, 4),
        "cv_r2": round(cv_r2, 3),
        "outside_range": outside,
        "ranges": ranges,
        "model_name": "Random Forest (300 trees, 7 inputs) trained on synthetic Mode 1 data",
    }
