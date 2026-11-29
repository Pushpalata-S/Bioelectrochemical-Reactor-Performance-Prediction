import pandas as pd, numpy as np
S = pd.read_pickle("out/_state.pkl")
X = lambda *a: dict(zip(["Original_Feature","Source","Standardized_Feature","Original_Unit","Standard_Unit","Transformation","Reason"], a))
M = [
 X("Wastewater_Type","S2–S5 (wording varies: 'Synthetic domestic wastewater', 'Swine slurry', 'Industrial wastewater (Coors WWTP)', 'raw sewage'…)","Wastewater_Type","—","category","Kept; 'Sewage'→'Sewage (raw)'; no other merges","Same quantity. Domestic / municipal / raw sewage / malt / brewery deliberately NOT merged (different matrices). Huggins2016 'Coors WWTP' kept as Industrial (brewery not stated)"),
 X("Initial_COD_mg_L (orig. 'CODinfluent (mg/L)', 'COD', 'COD-total', 'TCOD', 'SCOD')","S3 Table 1; S4 Tables 1–4","Initial_COD_mg_L","mg/L","mg/L","Retained; range-only values→NaN (4 rows)","Influent COD = initial COD for continuous and batch systems. NOTE: R042/R043 are SOLUBLE COD (flagged in provenance) – total vs soluble not harmonisable"),
 X("Input rate COD (kg/m³·d)","S5 Table 1","DISCARDED (not mapped)","kg COD/m³·d","—","Not used","Organic loading rate ≠ concentration; converting would need flow & volume that are not reported"),
 X("pH (influent/wastewater pH)","S4 Tables 1–2","pH","—","—","Retained; ranges (8.5–10.3, 6.3–7.1)→NaN","Influent pH only; ranges are not point observations"),
 X("Temperature ('reactor maintained at 30 °C')","S3 Methods","Temperature_C","°C","°C","Retained","Operating (reactor) temperature. Storage temperature 15 °C NOT used. Mansoorian 35 °C optimum belongs to a separate sweep→not assigned"),
 X("HRT (h)","S3 Table 1; S4; S2 narrative","HRT_h","h","h","Retained","Same definition"),
 X("HRT (days)","S4 Tables 1–4 (10 rows)","HRT_h","d","h","×24 (verified programmatically, 11/11 conversions correct)","Unit conversion only"),
 X("'t = 120 h of operation' (Shahid2021b)","S4 Table 3","DISCARDED","h","—","Not mapped","Batch operating time, NOT a hydraulic retention time"),
 X("External resistance ('polarized with an external resistance of 27 and 3 Ω'; '100 Ω')","S3 Methods; S2 narrative","External_Resistance_Ohm","Ω","Ω","Retained","Fixed external load = Rext"),
 X("Type of MFC / Structure of MFC","S3, S4, S5","MFC_Configuration","—","category","Kept 5 original classes; 'Other' (19 rows) split into 3 classes from original wording","'Other' (19 rows) lumped photosynthetic MFCs, CEM+AEM nutrient-recovery cells and integrated MFC–bioreactor systems — scientifically different designs"),
 X("Anode chamber / Andes type (anode type)","S3, S4, S5","Anode_Material","—","category","4 spelling/ordering merges; modifiers kept","Only genuinely identical materials merged (e.g. 'Graphite granules'='Granular graphite'). Felt≠plate≠brush preserved; 'GFB' (undefined) left NaN"),
 X("Cathode chamber / Cathode","S3, S4, S5","Cathode_Material","—","category","9 naming harmonisations; catalyst kept","Catalyst (Pt, AC, MnO2) is scientifically meaningful → preserved; 'Pt/C'→'Pt catalyst' (same thing)"),
 X("Anode volume (L) [single-chamber rows]; '70 mL' anode chamber","S5 Table 1; S4 Table 1","Reactor_Volume_L","L / mL","L","Retained; 70 mL→0.07 L","For a single-chamber MFC the anode chamber IS the reactor liquid volume (flagged as interpretation)"),
 X("Aux_Anode_Chamber_Volume_L, Aux_Cathode_Chamber_Volume_L","S4, S5","NOT merged (kept in provenance)","L","—","Not summed, not substituted","Dual-chamber/stack volumes: anode-only, anode+cathode and total stack volumes are different definitions. Offered as an OPTIONAL column only"),
 X("Reactor dimensions (φ4.0×33 cm), titles '90-liter', '45 L'","S3","NOT derived","cm / L","—","Left NaN","Total vs working volume unspecified; geometric volume ≠ liquid volume"),
 X("Aux_Separator (membrane)","S3–S5","DISCARDED from ML (kept in provenance)","—","—","—","Not one of the 10 approved features"),
 X("COD_Removal_pct, COD_Removal_Verification_pct, Target_Qualifier","S2–S5","TARGET (separate file)","%","%","Moved to MFC_targets_NOT_features.csv","Outcome variables – must never enter X (leakage)"),
 X("Power_Density, Power_Density_Unit, Power_Density_Basis, *_std","S2–S5","TARGET (separate file)","mW/m², W/m³ …","—","Moved to targets file unchanged","Outcome variables; area- vs volume-based are NOT interchangeable"),
 X("Study_ID, Source_ID, Paper_Title, Paper_Year, Original_Experiment_ID, Row_ID","prepared dataset","PROVENANCE file","—","—","Moved","Identifiers must not be features"),
 X("*_Source_Location (11 cols), Data_Extraction_Notes, Data_Quality_Flag","prepared dataset","PROVENANCE file","—","—","Moved","Traceability only"),
 X("Duplicate_Group_ID, Duplicate_Status","prepared dataset","PROVENANCE file (+ CV_Group)","—","—","Moved; used to build CV_Group","Needed for leakage-safe grouped CV"),
]
mapping = pd.DataFrame(M)
cat = S["cat"]
catmap = cat.groupby(["Feature","Before","After"]).size().reset_index(name="Rows_affected")
conv = S["conv"]
dups = S["fdup"][["Row_ID","Feature_Dup_Group"]].merge(S["raw"][["Row_ID","Study_ID","Source_ID"]])
dups["Decision"] = "Kept – different studies with identical recorded features (information missing, not duplication)"
known = pd.DataFrame([
 dict(Group="DG_01", Rows="R004, R005 (Dong2015 via S3) ↔ R054 (S5 ref 19)", Type="Possible same study reported in two reviews",
      Decision="Kept all 3 (R004/R005 are different COD/HRT conditions; R054 has different reported removal). Assigned one CV_Group 'Dong2015_cluster' so they never split across train/test"),
 dict(Group="DG_02", Rows="R007 (Ye2019a) ↔ R008 (Ye2020b)", Type="Identical power-density value, different conditions",
      Decision="Kept both; possible copy error in review S4 – target-side issue, flagged"),
 dict(Group="—", Rows="R001/R002 (Sugioka, 27 vs 3 Ω)", Type="Same study, different operating condition", Decision="Independent conditions – kept"),
 dict(Group="—", Rows="R011/R012 Tao2015; R023–R025 Shahid2021b; R026/R027 Shahid2021a; R042/R043 Malaeb2013", Type="Same study, different design variable",
      Decision="Independent conditions – kept; same CV_Group per study"),
 dict(Group="—", Rows="R007 Ye2019a / R014 Ye2019b / R008 Ye2020b", Type="Same research group, similar reactor", Decision="Not merged (different COD/HRT); consider grouping by lab in CV"),
])
desc = S["desc"]; miss = S["miss"].reset_index().rename(columns={"index":"Feature"})
outl = S["outl"]
ready = pd.DataFrame([
 ("Feature naming / column audit","✓","Exactly 10 columns, exact names, verified by assert"),
 ("Unit consistency","✓","All numerics in mg/L, –, °C, h, Ω, L; 11 day→h / mL→L conversions re-verified"),
 ("Categorical standardisation","✓","Spelling/synonym merges only; scientific distinctions preserved"),
 ("Duplicate check","✓","0 exact duplicates; 5 feature-identical rows from different studies kept & flagged; 1 cross-review cluster grouped"),
 ("Invalid values","✓","0 negative/impossible values"),
 ("Fabricated / imputed values","✓","None – no imputation, no derivation applied"),
 ("Data leakage (structure)","✓","Targets & IDs physically separated from X"),
 ("Missing values","✗","pH 96%, Temperature 97%, Rext 96%, Volume 88%, HRT 64%, COD 51% missing"),
 ("Sample size","✗","67 rows, 60 studies – far below what 10 mixed-type features need; at most ~20–35 rows usable per target"),
 ("Feature cardinality","⚠","Anode 21 / Cathode 22 / Wastewater 15 categories; 28 singleton categories"),
 ("Outliers","⚠","COD spans 20–73 828 mg/L (skew 3.8) – legitimate, needs log transform; 1 suspicious volume (R013)"),
 ("Multicollinearity","⚠","Cannot be assessed: only COD–HRT have ≥10 joint observations (ρ=0.39). Config/material/wastewater are confounded by study"),
 ("Class imbalance (if categorical target)","⚠","Categories have 1–20 rows; any class target will be imbalanced"),
 ("Target consistency","⚠","COD removal mixes total/soluble COD and MFC-only vs integrated system; PD mixes area/volume bases"),
 ("Additional data collection","Recommended","Primary-paper extraction of pH, T, Rext, volume, HRT; extract the 4 unextracted Sugioka conditions"),
], columns=["Check","Status","Detail"])
pipeline = pd.DataFrame({"Step": ["1 Raw sources","2 Extraction (prepared dataset)","3 Load as text","4 Missing-token harmonisation","5 Strict numeric parsing",
 "6 Unit-conversion verification","7 Categorical standardisation","8 Scientific validation","9 Duplicate analysis","10 Outlier analysis",
 "11 Split X / targets / provenance","12 EDA","13 Final audit","14 (later) ML preprocessing inside CV"],
 "What": ["S1–S5 papers (S1 contributed no rows)","67 rows × 42 cols with source locations","No automatic type coercion","'NaN','Not reported','—',blank→NaN",
 "Ranges, '<','>','~','±' → NaN + flag","Re-derive every d→h, mL→L from notes","Explicit maps only (see sheet)","Bounds: COD>0, 0<pH≤14, 0<T≤80 °C, HRT/Rext/Vol>0",
 "Exact, feature-level, cross-source","IQR (raw & log10), |z|>3, domain classification","3 files keyed by row order","Tables + 5 figures",
 "Columns, rows, no fabrication, conversions","Impute/encode/scale fitted on training folds only"]})
with pd.ExcelWriter("out/MFC_cleaning_report_tables.xlsx", engine="openpyxl") as w:
    for name, d in [("1_Feature_Mapping", mapping), ("2_Row_Audit", pd.DataFrame(S["log"])), ("3_Unit_Conversions", conv),
                    ("4_Categorical_Maps", catmap), ("5_Missing_Values", miss), ("6_Numeric_Summary", desc),
                    ("7_Categorical_Summary", S["catsum"]), ("8_Cardinality", S["card"]), ("9_Outliers", outl),
                    ("10_Duplicates_Feature", dups), ("11_Duplicates_Known", known),
                    ("12_Joint_Obs_Numeric", S["pair_n"].reset_index()), ("13_Spearman", S["sp"].round(2).reset_index()),
                    ("14_Config_x_Wastewater", S["cross_cfg_ww"].reset_index()), ("15_Anode_x_Config", S["cross_cfg_an"].reset_index()),
                    ("16_Cathode_x_Config", S["cross_cfg_ca"].reset_index()), ("17_COD_by_Wastewater", S["cod_by_ww"].reset_index()),
                    ("18_ML_Readiness", ready), ("19_Pipeline", pipeline)]:
        d.to_excel(w, sheet_name=name, index=False)
        ws = w.sheets[name]
        from openpyxl.styles import Font, PatternFill, Alignment
        for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2A78D6")
        for col in ws.columns:
            L = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, L + 2), 70)
            for c in col[1:]: c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
print(catmap.to_string()); print(S["cod_by_ww"])
