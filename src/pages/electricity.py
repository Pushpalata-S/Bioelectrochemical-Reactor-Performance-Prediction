"""Page 1: Electricity Generation Prediction (Power Density & Current Output)."""
import pandas as pd
import streamlit as st

from src.data_loader import get_feature_domains
from src.models import predict_electricity_single


def render_electricity_page():
    # Page Header & Subtitle
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h2 style="color: #0A192F; margin-bottom: 0.25rem; font-weight: 700;">
                Electricity Generation Prediction
            </h2>
            <p style="color: #475569; font-size: 1rem; margin-top: 0;">
                Estimate the electrical power density and current output of a bioelectrochemical reactor using its design and operating parameters.
            </p>
        </div>
    """, unsafe_allow_html=True)

    domains = get_feature_domains()

    # Form containing strictly the FOUR specified reactor parameters arranged in two columns
    with st.form("electricity_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            ww_list = domains["Wastewater_Type"]
            default_ww = "Sewage (raw)" if "Sewage (raw)" in ww_list else ww_list[0]
            ww_type = st.selectbox(
                "Wastewater Type",
                ww_list,
                index=ww_list.index(default_ww),
                help="Substrate feedstock type based on the curated experimental dataset.",
            )

            cod_val = st.number_input(
                "Initial COD Concentration (mg/L)",
                min_value=1.0,
                max_value=100000.0,
                value=500.0,
                step=50.0,
                help="Influent Chemical Oxygen Demand. Empirical training range: 20 – 73,828 mg/L.",
            )

        with col2:
            cfg_list = domains["MFC_Configuration"]
            default_cfg = "Tubular" if "Tubular" in cfg_list else cfg_list[0]
            mfc_cfg = st.selectbox(
                "MFC Configuration",
                cfg_list,
                index=cfg_list.index(default_cfg),
                help="Reactor architecture supported by the model.",
            )

            hrt_val = st.number_input(
                "Hydraulic Retention Time (HRT) (hours)",
                min_value=0.1,
                max_value=500.0,
                value=24.0,
                step=1.0,
                help="Hydraulic retention / contact time. Empirical training range: 6 – 288 hours.",
            )

        # Primary Submission Button
        submitted = st.form_submit_button("PREDICT POWER DENSITY & CURRENT", type="primary")

    # Handle Prediction Execution & Display Results
    if submitted:
        # Input Validation
        if cod_val <= 0:
            st.error("Validation Error: Initial COD Concentration must be greater than 0 mg/L.")
            return

        if hrt_val <= 0:
            st.error("Validation Error: Hydraulic Retention Time must be greater than 0 hours.")
            return

        # Check empirical training boundary advisories
        if cod_val > 75000.0:
            st.warning("Input Advisory: COD concentration exceeds the maximum experimental range (73,828 mg/L) in the training data.")
        if hrt_val > 288.0:
            st.warning("Input Advisory: HRT exceeds the maximum experimental retention time (288 hours) in the training data.")

        try:
            res = predict_electricity_single(
                wastewater_type=ww_type,
                configuration=mfc_cfg,
                initial_cod=cod_val,
                hrt=hrt_val,
            )

            pred_val = res["pred_power_density_mW_m2"]
            model_name = res["model_name"]

            # Display Both Outputs Clearly and Separately
            col_out1, col_out2 = st.columns(2)

            with col_out1:
                st.markdown(f"""
                    <div class="sci-result-box">
                        <div class="metric-label">Predicted Power Density</div>
                        <div class="metric-value">
                            {pred_val:,.2f}<span class="metric-unit">mW/m²</span>
                        </div>
                        <div class="metric-meta">
                            <strong>Model Used:</strong> {model_name}
                        </div>
                        <div style="margin-top: 0.6rem; font-size: 0.85rem; color: #334155; line-height: 1.45;">
                            Estimated electrical power generated per unit reference electrode area under steady-state operating conditions.
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            with col_out2:
                st.markdown("""
                    <div class="sci-result-box" style="border-left-color: #94A3B8; background: #F1F5F9;">
                        <div class="metric-label">Predicted Current</div>
                        <div class="metric-value" style="color: #64748B;">
                            Unavailable<span class="metric-unit">(mA)</span>
                        </div>
                        <div class="metric-meta">
                            <strong>Status:</strong> Target Data Missing from Dataset
                        </div>
                        <div style="margin-top: 0.6rem; font-size: 0.85rem; color: #475569; line-height: 1.45;">
                            Measured cell current (mA) was not recorded in the curated experimental dataset. 
                            Calculating current from power density would require assuming an unmeasured operating cell voltage, 
                            which would violate scientific accuracy.
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            # Research limitation note
            st.markdown("""
                <div class="sci-notice">
                    <strong>Research Notice:</strong> Predictions are exploratory estimates based on the available experimental dataset. 
                    Performance on unseen reactor studies may vary. Power density values are data-driven approximations and not laboratory guarantees.
                </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error computing prediction: {str(e)}")

    # Brief Scientific Explanation (2-3 lines + clean formula)
    st.markdown("""
        <div class="sci-explanation">
            <h4>Scientific Background</h4>
            <p style="margin: 0.25rem 0 0.5rem 0;">
                Power density represents the electrical power generated per unit reference electrode area. 
                It is calculated experimentally from operating voltage and current, normalized by projected electrode area.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.latex(r"P_{\text{area}} = \frac{V \cdot I}{A_{\text{anode}}}")
