"""
MFC ML benchmark on the literature-calibrated synthetic datasets.
Same protocol as the mid-evaluation: 11 algorithms (incl. mean baseline) benchmarked separately
for each target, R² / MAE / RMSE, then the best model is chosen.

  Mode 1 (Electricity generation): target = log10(Max_Power_Density_mW_m2)
  Mode 2 (Wastewater treatment)  : target = COD_Removal_pct

Protocol
  1. 80/20 train/test split (stratified by substrate), saved to data/
  2. 5-fold cross-validation on the TRAIN set only -> model ranking (best = highest mean CV R²)
  3. Each model refit on the full train set, scored once on the untouched TEST set
  4. Best model saved (joblib) + predictions, permutation importance, partial dependence
All preprocessing lives inside sklearn Pipelines, so it is fitted on training folds only (no leakage).
Usage: python train_models.py <synthetic_data_dir> <out_dir>
"""
import sys, os, json, warnings, time
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
warnings.filterwarnings("ignore")

SRC = sys.argv[1] if len(sys.argv) > 1 else "data_in"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
SEED = 42
for d in ("data", "results", "models", "figures"): os.makedirs(f"{OUT}/{d}", exist_ok=True)

OUTPUTS = ["OCV_mV", "Internal_Resistance_Ohm", "Max_Power_Density_mW_m2", "Max_Volumetric_Power_W_m3",
           "Power_Density_at_Rext_mW_m2", "Cell_Voltage_mV", "Current_Density_A_m2", "Coulombic_Efficiency_pct",
           "COD_Removal_pct", "Effluent_COD_mg_L", "COD_Removal_Rate_kg_m3_d", "Power_Density_mW_m2",
           "Normalized_Energy_Recovery_kWh_kgCOD"]
CAT = ["Substrate_Type", "MFC_Configuration", "Operation_Mode", "Anode_Material", "Cathode_Material", "Separator"]
SKEWED = ["Initial_COD_mg_L", "Buffer_mM", "Conductivity_mS_cm", "Ammonium_N_mg_L", "Electrode_Spacing_cm",
          "Reactor_Volume_L", "Anode_Area_cm2", "External_Resistance_Ohm", "HRT_h", "Organic_Loading_Rate_kg_m3_d"]
MODES = {
    "Mode1_Electricity": dict(file="MFC_Mode1_Electricity_Generation.csv", target="Max_Power_Density_mW_m2",
                              log=True, label="log10 Max power density (mW/m²)"),
    "Mode2_Wastewater": dict(file="MFC_Mode2_Wastewater_Treatment.csv", target="COD_Removal_pct",
                             log=False, label="COD removal (%)"),
}

def preprocessor(num, cat):
    skew = [c for c in num if c in SKEWED]; lin = [c for c in num if c not in SKEWED]
    return ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("sc", StandardScaler())]), skew),
        ("num", StandardScaler(), lin),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])

def models():
    k = ConstantKernel(1.0) * RBF(length_scale=3.0) + WhiteKernel(0.1)
    return {
        "Random Forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, random_state=SEED, n_jobs=4, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1),
        "Ridge": Ridge(alpha=1.0),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000),
        "K-Nearest Neighbours": KNeighborsRegressor(n_neighbors=7, weights="distance"),
        "SVR (RBF)": SVR(kernel="rbf", C=10.0, epsilon=0.05, gamma="scale"),
        "Gaussian Process": GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=SEED),
        "Mean baseline": DummyRegressor(strategy="mean"),
    }
FAMILY = {"Random Forest": "Ensemble", "Extra Trees": "Ensemble", "Gradient Boosting": "Ensemble", "XGBoost": "Boosting",
          "LightGBM": "Boosting", "Ridge": "Linear", "ElasticNet": "Linear", "K-Nearest Neighbours": "Instance-based",
          "SVR (RBF)": "Kernel-based", "Gaussian Process": "Probabilistic", "Mean baseline": "Baseline"}

def make_pipe(est, num, cat):
    # target standardised for every model (helps SVR / GP / KNN; harmless for trees)
    return TransformedTargetRegressor(regressor=Pipeline([("prep", preprocessor(num, cat)), ("model", est)]),
                                      transformer=StandardScaler())

summary = {}
for mode, cfg in MODES.items():
    t0 = time.time()
    df = pd.read_csv(f"{SRC}/{cfg['file']}")
    feats = [c for c in df.columns if c not in OUTPUTS + ["Sample_ID"]]
    num = [c for c in feats if c not in CAT]; cat = [c for c in feats if c in CAT]
    y_all = np.log10(df[cfg["target"]]) if cfg["log"] else df[cfg["target"]]
    tr_idx, te_idx = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df["Substrate_Type"])
    train, test = df.loc[tr_idx].reset_index(drop=True), df.loc[te_idx].reset_index(drop=True)
    train.to_csv(f"{OUT}/data/{mode}_train.csv", index=False); test.to_csv(f"{OUT}/data/{mode}_test.csv", index=False)
    Xtr, Xte = train[feats], test[feats]
    ytr = np.log10(train[cfg["target"]]) if cfg["log"] else train[cfg["target"]]
    yte = np.log10(test[cfg["target"]]) if cfg["log"] else test[cfg["target"]]
    cv = KFold(5, shuffle=True, random_state=SEED)
    rows, preds, fitted = [], {"Sample_ID": test["Sample_ID"], "Actual": yte.values}, {}
    for name, est in models().items():
        pipe = make_pipe(est, num, cat)
        s = cross_validate(pipe, Xtr, ytr, cv=cv, n_jobs=1,
                           scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"})
        pipe.fit(Xtr, ytr); p = pipe.predict(Xte); fitted[name] = pipe; preds[name] = p
        row = dict(Model=name, Family=FAMILY[name],
                   CV_R2_mean=s["test_r2"].mean(), CV_R2_sd=s["test_r2"].std(),
                   CV_MAE_mean=-s["test_mae"].mean(), CV_RMSE_mean=-s["test_rmse"].mean(),
                   Test_R2=r2_score(yte, p), Test_MAE=mean_absolute_error(yte, p),
                   Test_RMSE=mean_squared_error(yte, p) ** 0.5)
        if cfg["log"]:  # error back in physical units
            row["Test_MAE_mW_m2"] = mean_absolute_error(10 ** yte, 10 ** p)
            row["Test_median_abs_pct_error"] = float(np.median(np.abs(10 ** p - 10 ** yte) / 10 ** yte) * 100)
        rows.append(row); print(f"  {mode:18s} {name:22s} CV R2 {row['CV_R2_mean']:.3f}  test R2 {row['Test_R2']:.3f}")
    res = pd.DataFrame(rows).sort_values("CV_R2_mean", ascending=False).reset_index(drop=True)
    res.insert(0, "Rank_by_CV", range(1, len(res) + 1))
    res.round(4).to_csv(f"{OUT}/results/{mode}_model_comparison.csv", index=False)
    pd.DataFrame(preds).to_csv(f"{OUT}/results/{mode}_test_predictions_all_models.csv", index=False)
    best = res.iloc[0]["Model"]; bp = fitted[best]
    joblib.dump(dict(model=bp, features=feats, target=cfg["target"], log10_target=cfg["log"]), f"{OUT}/models/{mode}_best_{best.replace(' ', '_')}.joblib")
    pi = permutation_importance(bp, Xte, yte, n_repeats=20, random_state=SEED, scoring="r2", n_jobs=-1)
    imp = pd.DataFrame({"Feature": feats, "Importance_mean_R2_drop": pi.importances_mean, "Importance_sd": pi.importances_std}).sort_values("Importance_mean_R2_drop", ascending=False)
    imp.round(4).to_csv(f"{OUT}/results/{mode}_best_model_permutation_importance.csv", index=False)
    joblib.dump(dict(fitted=fitted, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, feats=feats, num=num, cat=cat, res=res, imp=imp,
                     best=best, cfg=cfg, train=train, test=test), f"{OUT}/models/_{mode}_state.joblib")
    summary[mode] = dict(target=cfg["target"] + (" (log10)" if cfg["log"] else ""), n_train=len(train), n_test=len(test),
                         n_features=len(feats), best_model=best, best_cv_r2=round(res.iloc[0]["CV_R2_mean"], 3),
                         best_test_r2=round(res.iloc[0]["Test_R2"], 3), best_test_mae=round(res.iloc[0]["Test_MAE"], 3),
                         baseline_test_r2=round(res.loc[res.Model == "Mean baseline", "Test_R2"].item(), 3),
                         seconds=round(time.time() - t0))
    print(json.dumps(summary[mode], indent=1))
json.dump(summary, open(f"{OUT}/results/summary.json", "w"), indent=1)
