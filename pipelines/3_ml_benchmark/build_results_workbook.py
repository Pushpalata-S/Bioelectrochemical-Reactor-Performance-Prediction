import pandas as pd, json
from openpyxl.styles import Font, PatternFill, Alignment
import sys
R = (sys.argv[1] if len(sys.argv) > 1 else ".") + "/results"
s = json.load(open(f"{R}/summary.json"))
summ = pd.DataFrame([dict(Mode=k, Target=v["target"], Train_rows=v["n_train"], Test_rows=v["n_test"], Features=v["n_features"],
                          Best_model_by_CV=v["best_model"], Best_CV_R2=v["best_cv_r2"], Best_Test_R2=v["best_test_r2"],
                          Best_Test_MAE=v["best_test_mae"], Mean_baseline_Test_R2=v["baseline_test_r2"]) for k, v in s.items()])
mid = pd.DataFrame([
 dict(Target="COD removal (%)", Mid_eval_data="67 literature rows (55 with target), 4 features", Mid_eval_best="Gaussian Process", Mid_eval_R2=-0.091, Mid_eval_baseline_R2=-0.056,
      Now_data="400 synthetic rows, 19 features", Now_best="Gradient Boosting (by CV)", Now_Test_R2=s["Mode2_Wastewater"]["best_test_r2"], Now_baseline_R2=s["Mode2_Wastewater"]["baseline_test_r2"]),
 dict(Target="Power density (log10 mW/m²)", Mid_eval_data="67 literature rows (40 with target), 4 features", Mid_eval_best="Random Forest", Mid_eval_R2=0.049, Mid_eval_baseline_R2=-0.064,
      Now_data="400 synthetic rows, 18 features", Now_best="Gaussian Process (by CV)", Now_Test_R2=s["Mode1_Electricity"]["best_test_r2"], Now_baseline_R2=s["Mode1_Electricity"]["baseline_test_r2"])])
mid["Note"] = "Synthetic test rows come from the same simulator as the training rows; see External_test sheet for real-data performance"
with pd.ExcelWriter(f"{R}/MFC_ML_results.xlsx", engine="openpyxl") as w:
    sheets = [("Summary", summ), ("Mid_eval_vs_now", mid),
              ("Mode1_model_comparison", pd.read_csv(f"{R}/Mode1_Electricity_model_comparison.csv")),
              ("Mode2_model_comparison", pd.read_csv(f"{R}/Mode2_Wastewater_model_comparison.csv")),
              ("Mode1_feature_importance", pd.read_csv(f"{R}/Mode1_Electricity_best_model_permutation_importance.csv")),
              ("Mode2_feature_importance", pd.read_csv(f"{R}/Mode2_Wastewater_best_model_permutation_importance.csv")),
              ("External_test", pd.read_csv(f"{R}/external_test_on_real_literature_rows.csv")),
              ("External_rows_used", pd.read_csv(f"{R}/external_test_real_rows_used.csv")),
              ("Mode1_test_predictions", pd.read_csv(f"{R}/Mode1_Electricity_test_predictions_all_models.csv").round(4)),
              ("Mode2_test_predictions", pd.read_csv(f"{R}/Mode2_Wastewater_test_predictions_all_models.csv").round(3))]
    for n, d in sheets:
        d.to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]
        for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2A78D6")
        for col in ws.columns:
            L = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, L + 2), 60)
            for c in col[1:]: c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
print(summ.to_string()); print(mid.to_string())
