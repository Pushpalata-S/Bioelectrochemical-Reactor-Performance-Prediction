"""
Unit and integration tests for the refactored minimal scientific Streamlit application with FOUR inputs.
Validates requirements:
1. Exactly two pages (Electricity Generation & Wastewater Treatment)
2. Professional scientific UI / UX layout
3. Exactly FOUR inputs per page:
   - Wastewater Type
   - MFC Configuration
   - Initial COD Concentration (mg/L)
   - Hydraulic Retention Time (HRT) (hours)
   Completely removed: Anode Material, Cathode Material, Anode/Cathode Electrode Type
4. Electricity outputs:
   - Predicted Power Density (mW/m²)
   - Predicted Current (mA) displayed separately and marked as Unavailable with explanation of missing target
5. Wastewater output:
   - Predicted COD Removal (%)
6. 4-feature machine learning pipelines and caching (Random Forest for Electricity, Gaussian Process for Wastewater)
7. Clean sidebar with no unnecessary cards or pages
8. Proper LaTeX mathematical formatting
"""
import sys
import unittest
from pathlib import Path

# Ensure root directory is on python path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from streamlit.testing.v1 import AppTest
from src.data_loader import get_feature_domains
from src.models import (
    get_trained_electricity_model,
    get_trained_wastewater_model,
    predict_electricity_single,
    predict_wastewater_single,
)

APP_PATH = str(root_dir / "app.py")


class TestFourFeatureDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.domains = get_feature_domains()

    def test_sidebar_navigation_two_pages_only(self):
        """Verify sidebar contains only the 2 requested navigation pages and unobtrusive footer."""
        at = AppTest.from_file(APP_PATH)
        at.run()
        self.assertEqual(len(at.exception), 0)

        # Check sidebar radio options
        self.assertEqual(len(at.sidebar.radio), 1)
        options = at.sidebar.radio[0].options
        self.assertEqual(options, ["Electricity Generation", "Wastewater Treatment"])

        # Check sidebar text elements
        sidebar_text = " ".join([m.value for m in at.sidebar.markdown])
        self.assertIn("MFC Analytics", sidebar_text)
        self.assertIn("Chemical Engineering Major Project", sidebar_text)

        # Ensure old removed items are NOT present
        self.assertNotIn("Project Overview", sidebar_text)
        self.assertNotIn("Model Benchmarking", sidebar_text)
        self.assertNotIn("Dataset Explorer", sidebar_text)
        self.assertNotIn("Scenario Comparison", sidebar_text)
        self.assertNotIn("Platform Status", sidebar_text)

    def test_page_1_electricity_generation_four_inputs_and_dual_outputs(self):
        """Verify Page 1 strictly has 4 inputs, PREDICT button, both power density and current outputs."""
        at = AppTest.from_file(APP_PATH)
        at.run()
        self.assertEqual(len(at.exception), 0)

        # Verify page heading and subtitle
        content = " ".join([m.value for m in at.markdown])
        self.assertIn("Electricity Generation Prediction", content)

        # 4 reactor inputs (2 selectbox, 2 number_input) + 2 electrical inputs for current
        selectbox_labels = [sb.label for sb in at.selectbox]
        number_input_labels = [ni.label for ni in at.number_input]

        self.assertEqual(selectbox_labels, ["Wastewater Type", "MFC Configuration"])
        self.assertEqual(number_input_labels, ["Initial COD Concentration (mg/L)", "Hydraulic Retention Time (HRT) (hours)",
                                               "pH Value", "External Resistance (Ω)", "Anode Area (cm²)"])

        # Ensure Anode and Cathode inputs are COMPLETELY absent
        self.assertNotIn("Anode Material", selectbox_labels)
        self.assertNotIn("Cathode Material", selectbox_labels)
        self.assertNotIn("Anode Electrode Type", selectbox_labels)
        self.assertNotIn("Cathode Electrode Type", selectbox_labels)

        # Check dropdown categories match dataset
        for sb in at.selectbox:
            domain_key = sb.label.replace(" ", "_")
            if domain_key in self.domains:
                self.assertEqual(sb.options, self.domains[domain_key])

        # Verify button text
        self.assertEqual(len(at.button), 1)
        self.assertEqual(at.button[0].label, "PREDICT POWER DENSITY & CURRENT")

        # Submit prediction
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)

        # Verify results section: both Power Density AND Current outputs displayed clearly and separately
        post_content = " ".join([m.value for m in at.markdown])
        self.assertIn("Predicted Power Density", post_content)
        self.assertIn("mW/m²", post_content)
        self.assertIn("Predicted Current", post_content)
        self.assertIn(">mA</span>", post_content)
        self.assertIn("A/m²", post_content)
        self.assertIn("trained on synthetic Mode 1 data", post_content)
        self.assertIn("Random Forest Regressor (300 trees, 4 features)", post_content)

        # Verify scientific explanation
        self.assertIn("Power density represents the electrical power generated per unit reference electrode area", post_content)
        
        # Verify LaTeX formula rendered
        self.assertTrue(len(at.latex) >= 1)
        self.assertIn(r"P_{\text{area}} = \frac{V \cdot I}{A_{\text{anode}}}", at.latex[0].value)

    def test_page_2_wastewater_treatment_four_inputs_and_prediction(self):
        """Verify Page 2 strictly has 4 inputs, PREDICT COD REMOVAL button, and COD removal output."""
        at = AppTest.from_file(APP_PATH)
        at.run()

        # Switch to Wastewater Treatment page
        at.sidebar.radio[0].set_value("Wastewater Treatment").run()
        self.assertEqual(len(at.exception), 0)

        # Verify page heading and subtitle
        content = " ".join([m.value for m in at.markdown])
        self.assertIn("Wastewater Treatment Prediction", content)

        # Verify strictly FOUR inputs exist (2 selectbox, 2 number_input)
        selectbox_labels = [sb.label for sb in at.selectbox]
        number_input_labels = [ni.label for ni in at.number_input]

        self.assertEqual(selectbox_labels, ["Wastewater Type", "MFC Configuration"])
        self.assertEqual(number_input_labels, ["Initial COD Concentration (mg/L)", "Hydraulic Retention Time (HRT) (hours)"])

        # Ensure Anode and Cathode inputs are COMPLETELY absent
        self.assertNotIn("Anode Material", selectbox_labels)
        self.assertNotIn("Cathode Material", selectbox_labels)
        self.assertNotIn("Anode Electrode Type", selectbox_labels)
        self.assertNotIn("Cathode Electrode Type", selectbox_labels)

        # Check dropdown categories match dataset
        for sb in at.selectbox:
            domain_key = sb.label.replace(" ", "_")
            if domain_key in self.domains:
                self.assertEqual(sb.options, self.domains[domain_key])

        # Verify button text
        self.assertEqual(len(at.button), 1)
        self.assertEqual(at.button[0].label, "PREDICT COD REMOVAL")

        # Submit prediction
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)

        # Verify results section
        post_content = " ".join([m.value for m in at.markdown])
        self.assertIn("Predicted COD Removal", post_content)
        self.assertIn("%", post_content)
        self.assertIn("Gaussian Process Regressor (RBF + WhiteKernel, 4 features)", post_content)

        # Verify scientific explanation
        self.assertIn("COD removal indicates the reduction in the chemical oxygen demand of wastewater", post_content)

        # Verify LaTeX formula rendered
        self.assertTrue(len(at.latex) >= 1)
        self.assertIn(r"\text{COD Removal (\%)}", at.latex[0].value)

    def test_no_broken_latex_formatting(self):
        """Verify that no broken LaTeX formatting like $P_{ ext{area}}$ appears in any source file."""
        for py_path in [root_dir / "app.py", root_dir / "src/pages/electricity.py", root_dir / "src/pages/wastewater.py"]:
            with open(py_path, "r", encoding="utf-8") as f:
                content = f.read()
                self.assertNotIn(chr(9) + "ext", content)
                self.assertNotIn("$P_{", content)

    def test_model_caching(self):
        """Verify that 4-feature models are cached and not re-instantiated on every call."""
        m_el_1 = get_trained_electricity_model()
        m_el_2 = get_trained_electricity_model()
        self.assertIs(m_el_1, m_el_2)

        m_ww_1 = get_trained_wastewater_model()
        m_ww_2 = get_trained_wastewater_model()
        self.assertIs(m_ww_1, m_ww_2)

    def test_electricity_prediction_four_features(self):
        """Verify 4-feature electricity prediction produces expected physical value."""
        res = predict_electricity_single(
            wastewater_type="Sewage (raw)",
            configuration="Tubular",
            initial_cod=500.0,
            hrt=24.0,
        )
        self.assertIn("pred_power_density_mW_m2", res)
        self.assertIn("model_name", res)
        self.assertEqual(res["unit"], "mW/m²")
        self.assertEqual(res["current_status"], "Unavailable")
        self.assertTrue(1.0 < res["pred_power_density_mW_m2"] < 1000.0)

    def test_current_prediction_synthetic_model(self):
        """Current model: positive mA for a mapped case, 'Not covered' for an unmapped type."""
        from src.current_model import predict_current_single
        res = predict_current_single("Sewage (raw)", "Tubular", 500.0, 24.0, 1000.0, 25.0, 7.0)
        self.assertEqual(res["status"], "OK")
        self.assertTrue(0.0 < res["current_mA"] < 100.0)
        self.assertAlmostEqual(res["current_mA"], res["current_density_A_m2"] * 25.0 * 0.1, places=2)
        self.assertGreater(res["cv_r2"], 0.7)
        # Lower load resistance should give more current
        low = predict_current_single("Sewage (raw)", "Tubular", 500.0, 24.0, 100.0, 25.0, 7.0)
        self.assertGreater(low["current_mA"], res["current_mA"])
        # Varying pH should produce valid current predictions
        res_ph6 = predict_current_single("Sewage (raw)", "Tubular", 500.0, 24.0, 1000.0, 25.0, 6.0)
        self.assertEqual(res_ph6["status"], "OK")
        self.assertTrue(0.0 < res_ph6["current_mA"] < 100.0)
        self.assertEqual(predict_current_single("Urine", "Tubular", 500.0, 24.0, 1000.0, 25.0, 7.0)["status"], "Not covered")
        self.assertEqual(predict_current_single("Sewage (raw)", "Constructed wetland-MFC", 500.0, 24.0, 1000.0, 25.0, 7.0)["status"], "Not covered")

    def test_wastewater_prediction_four_features(self):
        """Verify 4-feature wastewater prediction produces expected percentage."""
        res = predict_wastewater_single(
            wastewater_type="Sewage (raw)",
            configuration="Tubular",
            initial_cod=450.0,
            hrt=12.0,
        )
        self.assertIn("pred_cod_removal_pct", res)
        self.assertIn("model_name", res)
        self.assertEqual(res["unit"], "%")
        self.assertTrue(0.0 <= res["pred_cod_removal_pct"] <= 100.0)


if __name__ == "__main__":
    unittest.main()
