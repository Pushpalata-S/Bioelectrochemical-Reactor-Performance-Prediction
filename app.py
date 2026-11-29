"""
Bioelectrochemical Reactor Performance Prediction Dashboard
Main Streamlit Application Entry Point & Navigation Router.
"""
import streamlit as st

# Configure page settings
st.set_page_config(
    page_title="Bioelectrochemical Reactor Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import CUSTOM_CSS
from src.pages.electricity import render_electricity_page
from src.pages.wastewater import render_wastewater_page

# Inject custom CSS styling
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def main():
    # Sidebar Navigation & Platform Header
    with st.sidebar:
        st.markdown("""
        <div style="padding: 0.5rem 0 1rem 0;">
            <div style="display: flex; align-items: center; gap: 0.6rem;">
                <span style="font-size: 1.8rem;">⚡</span>
                <div>
                    <h3 style="margin: 0; color: #FFFFFF; font-size: 1.15rem; font-weight: 700; line-height: 1.2;">
                        MFC Analytics
                    </h3>
                    <span style="font-size: 0.72rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em;">
                        Performance Prediction
                    </span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Page Navigation: exactly TWO pages
        nav_options = [
            "Electricity Generation",
            "Wastewater Treatment",
        ]

        selected_page = st.radio(
            "Navigation Menu:",
            nav_options,
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Small, unobtrusive footer identifying this as a Chemical Engineering major project
        st.markdown("""
        <div style="font-size: 0.75rem; color: #94A3B8; text-align: center; margin-top: 2rem;">
            Chemical Engineering Major Project
        </div>
        """, unsafe_allow_html=True)

    # Main Body Router
    if selected_page == "Electricity Generation":
        render_electricity_page()
    elif selected_page == "Wastewater Treatment":
        render_wastewater_page()


if __name__ == "__main__":
    main()
