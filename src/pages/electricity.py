"""Page 1: Electricity Generation Prediction (Power Density & Current Output)."""
import pandas as pd
import streamlit as st

from src.data_loader import get_feature_domains
from src.models import predict_electricity_single
from src.current_model import predict_current_single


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

    # Form: biological and operational parameters + electrical parameters for current
    with st.form("electricity_prediction_form"):
        # Biological and operational parameters (two-column layout)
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

        with col2:
            cfg_list = domains["MFC_Configuration"]
            default_cfg = "Tubular" if "Tubular" in cfg_list else cfg_list[0]
            mfc_cfg = st.selectbox(
                "MFC Configuration",
                cfg_list,
                index=cfg_list.index(default_cfg),
                help="Reactor architecture supported by the model.",
            )

        col3, col4 = st.columns(2)
        with col3:
            cod_val = st.number_input(
                "Initial COD Concentration (mg/L)",
                min_value=1.0,
                max_value=100000.0,
                value=500.0,
                step=50.0,
                help="Influent Chemical Oxygen Demand. Empirical training range: 20 – 73,828 mg/L.",
            )

        with col4:
            hrt_val = st.number_input(
                "Hydraulic Retention Time (HRT) (hours)",
                min_value=0.1,
                max_value=500.0,
                value=24.0,
                step=1.0,
                help="Hydraulic retention / contact time. Empirical training range: 6 – 288 hours.",
            )

        col5, col6 = st.columns(2)
        with col5:
            ph_val = st.number_input(
                "pH Value",
                min_value=0.0,
                max_value=14.0,
                value=7.0,
                step=0.1,
                format="%.1f",
                help="pH represents the acidity or alkalinity of the wastewater influent (neutral: 7.0). Used actively in the current model.",
            )
        with col6:
            st.markdown("""
                <div style="font-size: 0.8rem; color: #64748B; margin-top: 1.8rem; line-height: 1.4;">
                    ℹ️ <em>pH is actively used in the current model (synthetic Mode 1 data). Literature power density model excludes pH due to &gt;95% missingness.</em>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("**Electrical parameters (used only for the current prediction)**")
        col7, col8 = st.columns(2)
        with col7:
            rext_val = st.number_input(
                "External Resistance (Ω)",
                min_value=1.0,
                max_value=10000.0,
                value=1000.0,
                step=50.0,
                help="Load resistor connected across the cell. Synthetic training range: 1 – 2,200 Ω.",
            )
        with col8:
            area_val = st.number_input(
                "Anode Area (cm²)",
                min_value=1.0,
                max_value=10000.0,
                value=25.0,
                step=5.0,
                help="Projected anode area. Synthetic training range: 5 – 4,651 cm².",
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

        if ph_val < 0.0 or ph_val > 14.0:
            st.error("Validation Error: pH Value must be within the physically valid range of 0.0 to 14.0.")
            return

        if rext_val <= 0:
            st.error("Validation Error: External Resistance must be greater than 0 Ω.")
            return

        if area_val <= 0:
            st.error("Validation Error: Anode Area must be greater than 0 cm².")
            return

        # Check empirical training boundary advisories
        if cod_val > 75000.0:
            st.warning("Input Advisory: COD concentration exceeds the maximum experimental range (73,828 mg/L) in the training data.")
        if hrt_val > 288.0:
            st.warning("Input Advisory: HRT exceeds the maximum experimental retention time (288 hours) in the training data.")
        if ph_val < 5.0 or ph_val > 9.5:
            st.warning("Input Advisory: pH is outside the typical exoelectrogenic microbial tolerance range (5.0 – 9.5).")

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

            cur = predict_current_single(
                wastewater_type=ww_type,
                configuration=mfc_cfg,
                initial_cod=cod_val,
                hrt=hrt_val,
                external_resistance=rext_val,
                anode_area_cm2=area_val,
                ph=ph_val,
            )

            with col_out2:
                if cur["status"] == "OK":
                    volt_mV = cur["current_mA"] * rext_val  # V = I x Rext (mA x ohm = mV)
                    st.markdown(f"""
                        <div class="sci-result-box">
                            <div class="metric-label">Predicted Current</div>
                            <div class="metric-value">
                                {cur["current_mA"]:,.3f}<span class="metric-unit">mA</span>
                            </div>
                            <div class="metric-meta">
                                <strong>Current density:</strong> {cur["current_density_A_m2"]:,.3f} A/m² &nbsp;|&nbsp;
                                <strong>Cell voltage (I × R<sub>ext</sub>):</strong> {volt_mV:,.0f} mV
                            </div>
                            <div class="metric-meta">
                                <strong>Model Used:</strong> {cur["model_name"]} (5-fold CV R² = {cur["cv_r2"]:.2f})
                            </div>
                            <div style="margin-top: 0.6rem; font-size: 0.85rem; color: #334155; line-height: 1.45;">
                                The literature dataset has no current values, so this model is trained on our
                                literature-calibrated synthetic Mode 1 data. Treat it as an estimate.
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    if cur["outside_range"]:
                        st.warning("Input Advisory: outside the synthetic training range for current: "
                                   + ", ".join(cur["outside_range"]) + ".")
                else:
                    st.markdown(f"""
                        <div class="sci-result-box" style="border-left-color: #94A3B8; background: #F1F5F9;">
                            <div class="metric-label">Predicted Current</div>
                            <div class="metric-value" style="color: #64748B;">
                                Not covered<span class="metric-unit">(mA)</span>
                            </div>
                            <div style="margin-top: 0.6rem; font-size: 0.85rem; color: #475569; line-height: 1.45;">
                                {cur["message"]}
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

    st.latex(r"P_{\text{area}} = \frac{V \cdot I}{A_{\text{anode}}}, \qquad I = \frac{V}{R_{\text{ext}}}, \qquad j = \frac{I}{A_{\text{anode}}}")
