"""Page 2: Wastewater Treatment Prediction (COD Removal Percentage, %)."""
import pandas as pd
import streamlit as st

from src.data_loader import get_feature_domains
from src.models import predict_wastewater_single


def render_wastewater_page():
    # Page Header & Subtitle
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h2 style="color: #0A192F; margin-bottom: 0.25rem; font-weight: 700;">
                Wastewater Treatment Prediction
            </h2>
            <p style="color: #475569; font-size: 1rem; margin-top: 0;">
                Estimate wastewater treatment performance using the predicted COD removal percentage.
            </p>
        </div>
    """, unsafe_allow_html=True)

    domains = get_feature_domains()

    # Form containing strictly the FOUR specified reactor parameters arranged in two columns
    with st.form("wastewater_prediction_form"):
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
                value=450.0,
                step=50.0,
                help="Influent Chemical Oxygen Demand. Empirical training range: 20 – 11,876 mg/L.",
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
                value=12.0,
                step=1.0,
                help="Hydraulic retention / contact time. Empirical training range: 2.5 – 288 hours.",
            )

        # Primary Submission Button
        submitted = st.form_submit_button("PREDICT COD REMOVAL", type="primary")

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
        if cod_val > 12000.0:
            st.warning("Input Advisory: COD concentration exceeds the maximum experimental range (11,876 mg/L) in the training data.")
        if hrt_val > 288.0:
            st.warning("Input Advisory: HRT exceeds the maximum experimental retention time (288 hours) in the training data.")

        try:
            res = predict_wastewater_single(
                wastewater_type=ww_type,
                configuration=mfc_cfg,
                initial_cod=cod_val,
                hrt=hrt_val,
            )

            pred_val = res["pred_cod_removal_pct"]
            model_name = res["model_name"]

            # Display Essential Results in a clean, minimal scientific container
            st.markdown(f"""
                <div class="sci-result-box">
                    <div class="metric-label">Predicted COD Removal</div>
                    <div class="metric-value">
                        {pred_val:.2f}<span class="metric-unit">%</span>
                    </div>
                    <div class="metric-meta">
                        <strong>Model Used:</strong> {model_name}
                    </div>
                    <div style="margin-top: 0.6rem; font-size: 0.875rem; color: #334155; line-height: 1.45;">
                        Estimated percentage reduction in chemical oxygen demand, representing the fraction of organic contaminants degraded by microbial consortia during retention.
                    </div>
                    <div class="sci-notice">
                        <strong>Research Notice:</strong> This is an empirical regression projection based on the available experimental dataset. 
                        Performance on unseen reactor studies may vary. Estimates serve as exploratory screening heuristics.
                    </div>
                </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error computing prediction: {str(e)}")

    # Brief Scientific Explanation (2 lines + clean formula)
    st.markdown("""
        <div class="sci-explanation">
            <h4>Scientific Background</h4>
            <p style="margin: 0.25rem 0 0.5rem 0;">
                COD removal indicates the reduction in the chemical oxygen demand of wastewater during treatment. 
                It reflects the overall efficiency of the bioelectrochemical reactor in oxidizing and removing organic contaminants.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.latex(r"\text{COD Removal (\%)} = \left(\frac{\text{Initial COD} - \text{Final COD}}{\text{Initial COD}}\right) \times 100")
