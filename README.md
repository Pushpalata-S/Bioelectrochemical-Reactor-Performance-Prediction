# Bioelectrochemical Reactor Performance Prediction

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-1.35+-teal.svg)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/Scikit--Learn-1.4+-orange.svg)](https://scikit-learn.org/)
[![Benchmarked Algorithms](https://img.shields.io/badge/Models-11%20Algorithms-green.svg)](#ml-benchmarking-results)
[![Scientific Validation](https://img.shields.io/badge/Validation-Study--Grouped%20CV%20%2B%20Mechanistic-navy.svg)](#scientific-framework)

An end-to-end scientific machine learning repository and minimal research dashboard for modeling, benchmarking, and predicting the performance of **Microbial Fuel Cells (MFCs)** and **Bioelectrochemical Systems (BES)**:
1. **Mode 1 (Electricity Generation):** Area-based Power Density ($P_{\text{area}}$, $\text{mW/m}^2$, on a $\log_{10}$ scale).
2. **Mode 2 (Wastewater Treatment):** Chemical Oxygen Demand Removal Efficiency ($COD_{\text{removal}}\ \%$).
3. **Electrical Current Output:** Scientific reporting of measured vs. unmeasured current data across literature sources.

---

## 🔬 Scientific Framework & Core Architecture

This repository unifies empirical literature benchmarking, mechanistic biophysical simulation, and an interactive 2-page scientific prediction interface into a cohesive chemical engineering analytics platform:

```
[Literature Review (67 rows, 5 papers)]
       │
       ├──> 1. Data Cleaning & Provenance Pipeline
       │        ├── 10 Standardized Features (`MFC_ML_ready_10features.csv`)
       │        ├── Target Caveats Identification (`MFC_targets_NOT_features.csv`)
       │        └── Provenance & CV Groups (`MFC_provenance_metadata.csv`)
       │
       ├──> 2. Cross-Study Data Leakage Analysis (Study-Grouped CV)
       │        └── Proves random split inflates R²; literature generalization bottleneck is missing data (>90% missing R_ext, pH, temp)
       │
       ├──> 3. Mechanistic Biophysical Simulation (Monod + Butler-Volmer + Ohmic losses)
       │        ├── Calibrated against experimental boundaries
       │        └── Generates 400 Mode 1 & 400 Mode 2 synthetic operational points
       │
       ├──> 4. 11-Algorithm Machine Learning Benchmark Suite
       │        ├── Mode 1 Best: Gaussian Process (R² = 0.891, RMSE = 60.1 mW/m²)
       │        ├── Mode 2 Best: Gradient Boosting (R² = 0.865, RMSE = 7.15% pts)
       │        └── External literature validation (identifies real-world transfer gap)
       │
       └──> 5. Minimal Scientific Streamlit Dashboard
                ├── Strictly 4 Engineering Inputs (Wastewater, MFC Config, COD, HRT)
                ├── Page 1: Electricity Generation Prediction (+ Current status disclaimer)
                └── Page 2: Wastewater Treatment Prediction (+ Physical bounds & interpretation)
```

---

## 📁 Repository Structure

```
Bioelectrochemical-Reactor-Performance-Prediction/
├── app.py                             # Main Streamlit dashboard application (minimal 2-page UI)
├── requirements.txt                   # Project dependency specifications
├── README.md                          # Comprehensive scientific & technical documentation
├── mfc_electricity_models.py          # Benchmark runner for electricity models on literature data
├── mfc_wastewater_models.py           # Benchmark runner for wastewater models on literature data
│
├── .streamlit/
│   └── config.toml                    # Professional scientific styling & theme configuration
│
├── data/
│   ├── MFC_ML_ready_10features.csv    # 10 cleaned features (literature, 67 rows)
│   ├── MFC_targets_NOT_features.csv   # Target measurements and caveat flags
│   ├── MFC_provenance_metadata.csv    # Study IDs, authors, and cross-validation group mappings
│   ├── literature/                    # Literature datasets and original CSV sources
│   │   ├── CSV for elec.csv           # Electricity dataset with in-sample/OOF predictions
│   │   ├── CSV for waste water.csv    # Wastewater dataset with in-sample/OOF predictions
│   │   ├── MFC_master_dataset.csv     # Master literature compilation
│   │   ├── MFC_ML_ready_10features.csv
│   │   ├── MFC_provenance_metadata.csv
│   │   └── MFC_targets_NOT_features.csv
│   ├── synthetic/                     # Mechanistically generated synthetic datasets
│   │   ├── MFC_Mode1_Electricity_Generation.csv (400 samples)
│   │   ├── MFC_Mode2_Wastewater_Treatment.csv   (400 samples)
│   │   ├── Mode1_bacteria_diagnostics.csv
│   │   └── Mode2_bacteria_diagnostics.csv
│   └── splits/                        # Deterministic 80/20 train-test splits
│       ├── Mode1_Electricity_train.csv
│       ├── Mode1_Electricity_test.csv
│       ├── Mode2_Wastewater_train.csv
│       └── Mode2_Wastewater_test.csv
│
├── pipelines/
│   ├── 1_data_cleaning/               # Data cleaning & exploratory analysis scripts
│   │   ├── clean_mfc.py               # Raw literature cleaning & standardization
│   │   ├── eda_figs.py                # EDA visualization generator
│   │   └── build_report_xlsx.py       # Excel cleaning report generator
│   ├── 2_synthetic_generation/        # Biophysical simulation & synthetic data generator
│   │   ├── mfc_model.py               # Monod growth + Butler-Volmer kinetics solver
│   │   ├── calib.py                   # Parameter calibration routine
│   │   ├── generate.py                # 400-point synthetic cohort generator
│   │   ├── validate.py                # Validation against physical MFC bounds
│   │   ├── figs.py                    # Mechanistic diagnostic figures generator
│   │   ├── workbook.py                # Excel documentation generator
│   │   └── run_all.sh                 # Pipeline bash runner
│   └── 3_ml_benchmark/                # 11-algorithm benchmark suite
│       ├── train_models.py            # Train, cross-validate, and evaluate 11 algorithms
│       ├── external_test.py           # Literature cross-domain external validation
│       ├── make_figures.py            # Model comparison charts & parity plots generator
│       ├── build_results_workbook.py  # Results workbook builder
│       └── run_all.sh                 # Pipeline bash runner
│
├── models/
│   ├── Mode1_Electricity_best_Gaussian_Process.joblib     # Best Mode 1 trained model
│   └── Mode2_Wastewater_best_Gradient_Boosting.joblib    # Best Mode 2 trained model
│
├── results/
│   ├── MFC_ML_results.xlsx            # Complete ML benchmark tables across both modes
│   ├── summary.json                   # Machine-readable evaluation metrics summary
│   ├── Mode1_Electricity_models_comparison.csv
│   ├── Mode2_Wastewater_models_comparison.csv
│   ├── Mode1_external_test_predictions.csv
│   ├── Mode2_external_test_predictions.csv
│   └── figures/                       # 28 publication-ready evaluation and diagnostic figures
│
├── docs/                              # Comprehensive technical reports
│   ├── MFC_Data_Cleaning_Report.md    # Literature data cleaning & missingness documentation
│   ├── MFC_Synthetic_Data_Method_Report.md # Biophysical simulation formulation
│   ├── MFC_ML_Results_Report.md       # Comprehensive ML benchmark report
│   ├── MFC_cleaning_report_tables.xlsx
│   ├── MFC_synthetic_documentation.xlsx
│   └── MFC_ML_Design_Dashboard_Technical_Report.md
│
├── src/                               # Application source code
│   ├── config.py                      # UI themes, color palettes, scientific tooltips
│   ├── data_loader.py                 # Dataset loading and validation routines
│   ├── models.py                      # ML inference pipelines & input preprocessing
│   ├── plots.py                       # Visualizations for results and diagnostics
│   └── pages/
│       ├── electricity.py             # Page 1: Electricity Generation Prediction
│       └── wastewater.py              # Page 2: Wastewater Treatment Prediction
│
└── tests/
    ├── test_refactored_app.py         # Dedicated test suite for the 2-page minimal UI
    └── test_dashboard.py              # Unit tests for data loaders, models, and plotting
```

---

## 📊 Empirical & Benchmark Findings

### 1. Literature Reality vs. The Random Split Illusion
Published MFC machine learning papers frequently report artificially high accuracy ($R^2 = 0.85\text{--}0.95$) by using standard random train-test splits. However, holding out entire publications via **Study-Grouped Cross-Validation** reveals the true picture:
- **Random Split:** The model memorizes laboratory-specific setup conditions (electrode spacing, conductivity, plumbing layout).
- **Study-Grouped Split:** Literature generalization collapses:
  - Electricity Generation: $R^2 \approx 0.05$ (Random Forest)
  - Wastewater Treatment: $R^2 \approx -0.09$ (No model beats naive mean prediction)
- **Root Cause:** Key governing electrochemical state variables are omitted from literature reporting:
  - External load resistance ($R_{\text{ext}}$): **$95.5\%$ missing**
  - Temperature: **$97.0\%$ missing**
  - pH: **$95.5\%$ missing**
  - Electrolyte conductivity: **$100\%$ unmeasured**

### 2. Mechanistic Simulation & Synthetic Benchmark
To bridge the gap between sparse literature and reliable ML benchmarking, a biophysical model was implemented incorporating:
- Anode substrate oxidation via Monod kinetics ($K_s$, $\mu_{\max}$)
- Anode and cathode electrochemical overpotentials via the Butler-Volmer equation ($\alpha$, $i_0$)
- Internal cell resistance ($R_{\text{int}} = R_{\text{ohmic}} + R_{\text{charge\_transfer}}$)

#### Mode 1: Electricity Generation Benchmark ($N = 320$ train, $N = 80$ test)
*Target: Area-based Power Density ($\log_{10}\ \text{mW/m}^2$)*

| Rank | Model | Test $R^2$ | Test RMSE ($\log_{10}$) | Test MAE ($\log_{10}$) | Test MAE ($\text{mW/m}^2$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Gaussian Process** | **0.891** | **0.324** | **0.231** | **60.1** |
| 2 | Gradient Boosting | 0.880 | 0.339 | 0.244 | 67.8 |
| 3 | Random Forest | 0.875 | 0.347 | 0.252 | 68.3 |
| 4 | LightGBM | 0.865 | 0.360 | 0.267 | 76.5 |
| 5 | XGBoost | 0.858 | 0.369 | 0.274 | 79.2 |
| 6 | SVR (RBF) | 0.835 | 0.398 | 0.298 | 84.1 |
| 7 | Ridge Regression | 0.762 | 0.479 | 0.380 | 115.4 |
| 8 | ElasticNet | 0.751 | 0.490 | 0.391 | 119.8 |
| 9 | KNN | 0.742 | 0.499 | 0.395 | 124.0 |
| 10 | Extra Trees | 0.710 | 0.529 | 0.412 | 131.2 |
| 11 | Baseline (Mean) | -0.012 | 0.985 | 0.792 | 312.4 |

#### Mode 2: Wastewater Treatment Benchmark ($N = 320$ train, $N = 80$ test)
*Target: COD Removal Efficiency ($\%$)*

| Rank | Model | Test $R^2$ | Test RMSE (% pts) | Test MAE (% pts) | Within $\pm 5\%$ pts |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Gradient Boosting** | **0.865** | **7.15** | **5.42** | **72.5%** |
| 2 | Random Forest | 0.858 | 7.33 | 5.58 | 71.3% |
| 3 | LightGBM | 0.852 | 7.48 | 5.69 | 70.0% |
| 4 | Gaussian Process | 0.849 | 7.56 | 5.75 | 68.8% |
| 5 | XGBoost | 0.841 | 7.76 | 5.91 | 66.3% |
| 6 | SVR (RBF) | 0.812 | 8.43 | 6.45 | 61.3% |
| 7 | Extra Trees | 0.785 | 9.01 | 7.02 | 57.5% |
| 8 | KNN | 0.764 | 9.44 | 7.31 | 55.0% |
| 9 | Ridge Regression | 0.698 | 10.68 | 8.42 | 47.5% |
| 10 | ElasticNet | 0.682 | 10.96 | 8.68 | 46.3% |
| 11 | Baseline (Mean) | -0.015 | 19.52 | 15.68 | 21.3% |

### 3. External Literature Cross-Validation
When models trained on the synthetic dataset are evaluated directly against the 4 common features in the real literature dataset, cross-domain $R^2$ becomes negative. This confirms that without reporting $R_{\text{ext}}$, conductivity, and temperature, no ML model can transfer seamlessly across independent experimental setups.

### 4. Electrical Current Status
- **Measured Current Status:** Thorough inspection of all datasets (`CSV for elec.csv`, `MFC_master_dataset.csv`, `MFC_ML_ready_10features.csv`, and synthetic sets) confirmed that **no measured current target exists** in literature data.
- **Scientific Integrity Policy:** Rather than fabricating synthetic current or calculating it from assumed cell voltages, the dashboard marks Current (mA) as **Unavailable** and displays a scientific explanation.

---

## 🖥️ Streamlit Research Dashboard

The user interface is designed specifically for chemical engineering researchers and follows a strict minimal scientific design.

### Design Principles:
- **Clean Scientific Aesthetics:** Crisp white/light-grey background, deep navy (`#0A192F`) typography, and teal (`#0D9488`) accent highlights.
- **Strictly Two Pages:**
  1. `Electricity Generation Prediction`
  2. `Wastewater Treatment Prediction`
- **Exactly Four Input Parameters:**
  1. **Wastewater Type** (Categorical dropdown: Acetate, Domestic, Brewery, etc.)
  2. **MFC Configuration** (Categorical dropdown: Single-Chamber, Two-Chamber)
  3. **Initial COD Concentration** (Numerical input in $\text{mg/L}$)
  4. **Hydraulic Retention Time (HRT)** (Numerical input in $\text{hours}$)
- **No Hidden Electrode Inputs:** Anode and cathode materials are excluded from inputs and modeling pipelines.
- **Clear Flow:** Input Parameters $\to$ Predict Button $\to$ Prediction Results $\to$ Scientific Interpretation.

---

## 🚀 Installation & Local Execution

### 1. Prerequisites
- Python 3.10 or 3.11
- Git

### 2. Clone the Repository
```bash
git clone https://github.com/Pushpalata-S/Bioelectrochemical-Reactor-Performance-Prediction.git
cd Bioelectrochemical-Reactor-Performance-Prediction
```

### 3. Setup Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Launch the Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 6. Run the Pipelines
- **Data Cleaning:**
  ```bash
  python pipelines/1_data_cleaning/clean_mfc.py
  ```
- **Synthetic Data Generation:**
  ```bash
  python pipelines/2_synthetic_generation/generate.py
  ```
- **ML Model Benchmarking:**
  ```bash
  python pipelines/3_ml_benchmark/train_models.py
  ```

### 7. Run Unit & Regression Tests
```bash
pytest tests/
# Or run individual test suites:
python tests/test_refactored_app.py
python tests/test_dashboard.py
```

---

## 📚 Technical Documentation & Reports

Detailed technical methodologies are available in `docs/`:
- [`MFC_Data_Cleaning_Report.md`](docs/MFC_Data_Cleaning_Report.md): Detailed 67-row literature cleaning, missingness analysis, and target caveats.
- [`MFC_Synthetic_Data_Method_Report.md`](docs/MFC_Synthetic_Data_Method_Report.md): Complete Monod and Butler-Volmer kinetics formulations.
- [`MFC_ML_Results_Report.md`](docs/MFC_ML_Results_Report.md): In-depth 11-algorithm benchmark analysis and error profiles.
- [`MFC_ML_results.xlsx`](results/MFC_ML_results.xlsx): Comprehensive numerical benchmark tables and cross-validation summaries.

---

## ⚖️ Scientific Disclaimer
Predictions generated by this dashboard are exploratory engineering estimates designed to assist researchers in screening reactor operational parameters. Due to literature reporting omissions in external resistance and solution conductivity, physical benchtop validation remains essential.
