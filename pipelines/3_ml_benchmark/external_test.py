"""
External check: models trained ONLY on synthetic data, tested on the REAL literature rows.
Real rows have almost no pH / temperature / resistance, so this uses the 4 dashboard features
from the mid-evaluation: Wastewater type, MFC configuration, Initial COD, HRT.
Real wastewater / configuration names are mapped to the synthetic categories (table saved).
Rows whose category has no synthetic equivalent, or whose target has a caveat, are excluded.
Missing COD / HRT in a real row -> synthetic-train median for that substrate (stated imputation).
Usage: python external_test.py <synthetic_dir> <real_features.csv> <real_targets.csv> <out_dir>
"""
import sys, numpy as np, pandas as pd, warnings
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")
SYN, RF_, RT_, OUT = sys.argv[1:5]

WW_MAP = {"Domestic wastewater": "Domestic wastewater", "Municipal wastewater": "Domestic wastewater",
          "Sewage (raw)": "Domestic wastewater", "Synthetic wastewater": "Synthetic wastewater",
          "Brewery wastewater": "Brewery wastewater", "Malt wastewater": "Brewery wastewater",
          "Swine wastewater": "Swine wastewater", "Dairy wastewater": "Dairy wastewater",
          "Landfill leachate": "Landfill leachate", "Kitchen-waste digestate": "Food processing wastewater",
          "Slaughterhouse wastewater": "Food processing wastewater", "Vegetable-oil industry wastewater": "Food processing wastewater"}
CFG_MAP = {"Single-chamber": "Single-chamber air-cathode", "Dual-chamber": "Dual-chamber", "Tubular": "Tubular",
           "Stacked": "Stacked air-cathode", "Constructed wetland-MFC": "Constructed wetland-MFC"}
F4 = ["Substrate_Type", "MFC_Configuration", "Initial_COD_mg_L", "HRT_h"]

real = pd.concat([pd.read_csv(RF_), pd.read_csv(RT_)], axis=1)
real["Substrate_Type"] = real.Wastewater_Type.map(WW_MAP)
real["MFC_Configuration_syn"] = real.MFC_Configuration.map(CFG_MAP)

def pipe(est):
    pre = ColumnTransformer([("log", Pipeline([("l", FunctionTransformer(np.log1p)), ("s", StandardScaler())]), ["Initial_COD_mg_L", "HRT_h"]),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Substrate_Type", "MFC_Configuration"])])
    return Pipeline([("prep", pre), ("m", est)])
MODELS = {"Random Forest": RandomForestRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1),
          "Extra Trees": ExtraTreesRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1),
          "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42),
          "Gaussian Process": GaussianProcessRegressor(ConstantKernel() * RBF(3.0) + WhiteKernel(0.1), normalize_y=True, random_state=42),
          "Mean baseline": DummyRegressor()}

rows, preds, maps = [], [], []
for mode, f, tgt_syn, tgt_real, log in [
        ("Mode1_Electricity", "MFC_Mode1_Electricity_Generation.csv", "Max_Power_Density_mW_m2", "Power_Density_mW_per_m2_std", True),
        ("Mode2_Wastewater", "MFC_Mode2_Wastewater_Treatment.csv", "COD_Removal_pct", "COD_Removal_pct", False)]:
    syn = pd.read_csv(f"{SYN}/{f}")
    r = real[real[tgt_real].notna() & real.Substrate_Type.notna() & real.MFC_Configuration_syn.notna() & real.Target_Caveat.isna()].copy()
    r = r[r.MFC_Configuration_syn.isin(syn.MFC_Configuration.unique()) & r.Substrate_Type.isin(syn.Substrate_Type.unique())]
    r["MFC_Configuration"] = r.MFC_Configuration_syn
    med = syn.groupby("Substrate_Type")[["Initial_COD_mg_L", "HRT_h"]].median()
    r["COD_imputed"] = r.Initial_COD_mg_L.isna(); r["HRT_imputed"] = r.HRT_h.isna()
    for c in ("Initial_COD_mg_L", "HRT_h"):
        r[c] = r[c].fillna(r.Substrate_Type.map(med[c]))
    ys = np.log10(syn[tgt_syn]) if log else syn[tgt_syn]
    yr = np.log10(r[tgt_real].clip(lower=0.01)) if log else r[tgt_real]
    for name, est in MODELS.items():
        p = pipe(est).fit(syn[F4], ys).predict(r[F4])
        rows.append(dict(Mode=mode, Model=name, n_real_rows=len(r), n_rows_with_imputed_COD_or_HRT=int((r.COD_imputed | r.HRT_imputed).sum()),
                         External_R2=r2_score(yr, p), External_MAE=mean_absolute_error(yr, p),
                         Bias_mean_pred_minus_actual=float(np.mean(p - yr))))
        for rid, a, pp in zip(r.Row_ID, yr, p): preds.append(dict(Mode=mode, Model=name, Row_ID=rid, Actual=a, Predicted=pp))
    maps.append(r[["Row_ID", "Wastewater_Type", "Substrate_Type", "MFC_Configuration", "Initial_COD_mg_L", "HRT_h", "COD_imputed", "HRT_imputed", tgt_real]].assign(Mode=mode))
res = pd.DataFrame(rows).round(3)
res.to_csv(f"{OUT}/results/external_test_on_real_literature_rows.csv", index=False)
pd.DataFrame(preds).round(4).to_csv(f"{OUT}/results/external_test_predictions.csv", index=False)
pd.concat(maps).to_csv(f"{OUT}/results/external_test_real_rows_used.csv", index=False)
print(res.to_string())
