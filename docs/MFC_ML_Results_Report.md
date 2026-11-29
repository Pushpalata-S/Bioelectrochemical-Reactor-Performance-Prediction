# MFC ML project on synthetic data: models, results and best performer

This uses the same protocol as the mid-evaluation: 11 algorithms, including a mean baseline, benchmarked separately for each target.

What changed is the data. The models now train on the two literature-calibrated synthetic datasets, 400 rows each with 18 to 19 features, instead of the 67 sparse literature rows.


## Headline result

| Mode | Target | Best model (chosen by CV) | CV R² | Test R² | Test MAE | Mean baseline test R² |
|---|---|---|---:|---:|---:|---:|
| Mode 1: Electricity generation | log10 max power density (mW/m²) | **Gaussian Process** | 0.893 | 0.891 | 0.099 log10 (≈ 113 mW/m², median error 19 %) | −0.037 |
| Mode 2: Wastewater treatment | COD removal (%) | **Gradient Boosting** | 0.891 | 0.865 | 6.96 percentage points | −0.005 |

**How the best model was picked.** It is the model with the highest mean 5-fold cross-validation R² on the training set. The test set was used only once, at the end, so the choice is not tuned to the test data.

**Mode 2 is a near tie.** The top five models are within one CV standard deviation of each other (CV R² 0.875 to 0.891, SD about 0.024):

- Gradient Boosting
- XGBoost
- Gaussian Process
- LightGBM
- SVR

SVR and Gaussian Process actually score highest on the test set (0.912 and 0.910). Report it as "Gradient Boosting is best by CV, and four other models perform statistically the same".


## Mid-evaluation vs now

| Target | Mid-evaluation (67 real rows, 4 features) | Now (400 synthetic rows, 18 to 19 features) |
|---|---|---|
| COD removal | Best: Gaussian Process, R² −0.091 (did not beat the baseline) | Best: Gradient Boosting, test R² 0.865 |
| Power density | Best: Random Forest, R² +0.049 | Best: Gaussian Process, test R² 0.891 |

The jump is real for the synthetic data, but read the next section before presenting it.


## The external check: please present this too

We also trained the models on synthetic data only and tested them on the real literature rows. Real rows have almost no pH, temperature or resistance values, so this test uses the 4 dashboard features from the mid-evaluation:

- wastewater type
- configuration
- initial COD
- HRT

Real category names were mapped onto the synthetic categories. Rows with no equivalent, or with a target caveat, were excluded.

| Mode | Real rows used | Gradient Boosting R² | Bias | Mean baseline R² |
|---|---:|---:|---:|---:|
| Mode 1 power (log10) | 20 | −0.69 | +0.81 (predicts about 6× too high) | −0.71 |
| Mode 2 COD removal | 28 | −0.79 | −16.7 points (predicts too low) | −0.68 |

**The models trained on synthetic data do not transfer to the real literature rows.** There are four reasons:

1. **Different populations.** Mode 1 synthetic data is mostly lab cells tuned for power (acetate, buffer). The real power rows are mostly real-wastewater stacks and pilots with much lower power. Real COD removal is skewed high (median 83 %), because papers mostly report reactors that worked well.
2. **Missing inputs.** COD or HRT had to be filled with the synthetic median for most real rows: 18 of 20 in Mode 1 and 18 of 28 in Mode 2.
3. **Few features.** Four features cannot capture what drives a real reactor.
4. **Very small test sets.** 20 to 28 rows from many different studies.

**How to say it in the viva:** "On synthetic data the models reach R² of about 0.87 to 0.89. On real literature data they don't generalise. That gap shows the problem is real data quality and coverage, not the algorithm. It confirms our mid-evaluation conclusion, and it's why the next step is collecting complete real data (pH, temperature, resistance, conductivity) to fine-tune or retrain on."

Hiding this table would be risky. A professor who asks "how does it do on real data?" would find the gap anyway.


## What the models learned

**Mode 1 (power)**, ranked by permutation importance:

1. Conductivity
2. Cathode material
3. pH
4. Initial COD
5. Anode material

These match the physics: ohmic loss, the cathode reaction and bacterial activity.

**Mode 2 (COD removal):** HRT and the BOD₅/COD ratio dominate. Organic loading rate, temperature and pH come next. This matches the mass balance and biodegradability.

**Partial-dependence plots (M*_10)** show the learned effects:

- removal rises with HRT and flattens after about 100 h
- the pH effect is bell-shaped
- removal rises with temperature


## Method (same as mid-evaluation, new data)

1. **Data:** the Mode 1 and Mode 2 synthetic CSVs (400 rows each, no missing values).
2. **Split:** 80 % train (320 rows) and 20 % test (80 rows), stratified by substrate type, random seed 42. Saved in `data/`.
3. **Preprocessing,** all inside a scikit-learn Pipeline so it is fitted on training folds only:
   - log1p and standard scaling for skewed numerics (COD, ammonia, volume, area, resistance, HRT, conductivity, spacing, buffer, organic loading rate)
   - standard scaling for the other numerics
   - one-hot encoding for the 6 categorical features
   - the target is standardised as well
4. **Targets:** log10 max power density (Mode 1) and COD removal % (Mode 2). Other output columns (voltage, CE, current, and so on) are never used as inputs, to avoid leakage.
5. **Models (11):** Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, Ridge, ElasticNet, K-Nearest Neighbours, SVR (RBF), Gaussian Process, and a mean baseline.
6. **Evaluation:** 5-fold CV on train (R², MAE, RMSE), then each model is refit on the full train set and scored once on test.
7. **Best model:** highest CV R². It is saved as a `.joblib` file, with permutation importance and partial dependence computed for it.
8. **External check:** synthetic-trained 4-feature models tested on the real literature rows.


## Files in this folder

| Folder / file | Contents |
|---|---|
| `data/` | Mode1/Mode2 train and test CSVs, plus the full synthetic datasets |
| `models/` | Best model per mode (`*_best_*.joblib`) and the full training state |
| `results/MFC_ML_results.xlsx` | All tables in one workbook (10 sheets) |
| `results/*_model_comparison.csv` | CV and test metrics for all 11 models |
| `results/*_test_predictions_all_models.csv` | Every model's prediction for each test row |
| `results/*_permutation_importance.csv` | Feature importance of the best model |
| `results/external_test_*.csv` | Real-data check: metrics, predictions, rows used and their mapping |
| `figures/M1_*`, `figures/M2_*` | 10 figures per mode: target, features, categories, coverage, correlation, R² comparison, MAE comparison, predicted vs actual, importance, partial dependence |
| `figures/EXT_*` | External test plot |
| `code/` | All scripts; `run_all.sh` reruns everything |


## Rerun

```text
pip install scikit-learn xgboost lightgbm pandas matplotlib openpyxl joblib
bash code/run_all.sh
```
