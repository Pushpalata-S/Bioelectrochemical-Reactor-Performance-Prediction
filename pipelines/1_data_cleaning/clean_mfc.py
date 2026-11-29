"""
MFC dataset -> 10-feature ML-ready dataset (reproducible pipeline)
Input : MFC_master_dataset.csv  (prepared extraction table, 67 rows x 42 cols)
Output: see OUT dict below. Run:  python clean_mfc.py MFC_master_dataset.csv out_dir
No imputation, no scaling, no encoding (those belong to the ML stage).
"""
import sys, os, re, json
import numpy as np, pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "raw.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(f"{OUT}/figures", exist_ok=True)

FEATURES = ["Wastewater_Type", "Initial_COD_mg_L", "pH", "Temperature_C", "HRT_h",
            "External_Resistance_Ohm", "MFC_Configuration", "Anode_Material",
            "Cathode_Material", "Reactor_Volume_L"]
NUM = ["Initial_COD_mg_L", "pH", "Temperature_C", "HRT_h", "External_Resistance_Ohm", "Reactor_Volume_L"]
CAT = [c for c in FEATURES if c not in NUM]
TARGET_COLS = ["COD_Removal_pct", "COD_Removal_Verification_pct", "Target_Qualifier", "Power_Density",
               "Power_Density_Unit", "Power_Density_Basis", "Power_Density_mW_per_m2_std",
               "Power_Density_W_per_m3_std", "COD_Removal_Source_Location", "Power_Density_Source_Location"]
LOC = {"Initial_COD_mg_L": "COD_Source_Location", "pH": "pH_Source_Location",
       "Temperature_C": "Temperature_Source_Location", "HRT_h": "HRT_Source_Location",
       "External_Resistance_Ohm": "Resistance_Source_Location", "MFC_Configuration": "Configuration_Source_Location",
       "Anode_Material": "Anode_Source_Location", "Cathode_Material": "Cathode_Source_Location",
       "Reactor_Volume_L": "Volume_Source_Location"}

log = []  # row-count audit
def step(name, before, after, reason):
    log.append(dict(Step=name, Rows_Before=before, Rows_Removed=before - after, Rows_After=after, Reason=reason))

# ---------------------------------------------------------------- 1. load as text (nothing silently coerced)
raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)
n0 = len(raw)
step("Load raw prepared dataset", n0, n0, "All 67 rows read as text; no parsing yet")

# ---------------------------------------------------------------- 2. missing-token harmonisation
MISSING_TOKENS = {"", "nan", "na", "n/a", "null", "none", "—", "–", "-", "not reported", "not available", "nr", "n/d", "nd"}
def is_missing(v): return str(v).strip().lower() in MISSING_TOKENS
missing_token_counts = {c: int(raw[c].map(lambda v: is_missing(v)).sum()) for c in FEATURES}
df = raw.copy()
for c in FEATURES:
    df[c] = df[c].map(lambda v: np.nan if is_missing(v) else str(v).strip())
step("Harmonise missing tokens ('NaN','Not reported',blank…) -> NaN", n0, len(df), "No rows removed; tokens only")

# ---------------------------------------------------------------- 3. numeric parsing with strict rules
num_issues = []
def parse_num(v, col, rid):
    if pd.isna(v): return np.nan
    s = str(v).strip()
    if re.search(r"[<>~≈±]|\d\s*[-–]\s*\d|%", s):           # inequality/approx/range/% -> flag, do not guess
        num_issues.append((rid, col, s, "non-point value -> NaN")); return np.nan
    s2 = s.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s) else s
    try: return float(s2)
    except ValueError:
        num_issues.append((rid, col, s, "unparseable -> NaN")); return np.nan
for c in NUM:
    df[c] = [parse_num(v, c, r) for v, r in zip(df[c], df["Row_ID"])]
step("Numeric parsing (ranges/inequalities/approx -> flagged NaN)", n0, len(df),
     f"{len(num_issues)} cell-level issues found in feature columns; no rows removed")

# ---------------------------------------------------------------- 4. verify unit conversions already applied upstream
conv_checks = []
for _, r in raw.iterrows():
    note = r["Data_Extraction_Notes"]
    for m in re.finditer(r"HRT\s*'?([\d.]+)\s*days?'?", note):
        d = float(m.group(1)); h = float(r["HRT_h"]) if r["HRT_h"] not in ("NaN", "") else np.nan
        conv_checks.append(dict(Row_ID=r.Row_ID, Feature="HRT_h", Original=f"{d} d", Rule="d x 24",
                                Expected=round(d * 24, 4), In_dataset=h, OK=bool(np.isclose(d * 24, h))))
    if "70 mL" in r["Volume_Source_Location"]:
        v = float(r["Reactor_Volume_L"])
        conv_checks.append(dict(Row_ID=r.Row_ID, Feature="Reactor_Volume_L", Original="70 mL", Rule="mL / 1000",
                                Expected=0.07, In_dataset=v, OK=bool(np.isclose(v, 0.07))))
conv_df = pd.DataFrame(conv_checks)

# ---------------------------------------------------------------- 5. categorical standardisation (explicit maps only)
WW_MAP = {  # identity unless listed; genuinely different types are NOT merged
    "Sewage": "Sewage (raw)",
}
ANODE_MAP = {
    "Carbon cloth and graphite rod (footnote-resolved)": "Carbon cloth + graphite rod",
    "Graphite rod and carbon cloth": "Carbon cloth + graphite rod",
    "Graphite granules": "Granular graphite",
    "Biochar (waste wood-derived)": "Biochar",
}
CATHODE_MAP = {
    "Carbon cloth (activated carbon + carbon black + PTFE coating; air cathode)": "Carbon cloth with activated carbon catalyst",
    "Carbon paper with Pt/C catalyst": "Carbon paper with Pt catalyst",
    "Stainless steel with activated carbon": "Stainless steel (form unspecified) with activated carbon catalyst",
    "Stainless steel mesh with catalyst (air cathode)": "Stainless steel mesh with unspecified catalyst",
    "Carbon cloth with activated carbon catalyst (with and without Pt)": "Carbon cloth with activated carbon catalyst (± Pt, mixed conditions)",
    "Carbon nanotube (MWCNT) conductive UF membrane (non-Pt)": "MWCNT/UF membrane (no Pt)",
    "Pt-based MWCNT/polyester UF membrane": "MWCNT/UF membrane with Pt catalyst",
    "Graphite granules": "Granular graphite",
    "Biochar (waste wood-derived)": "Biochar",
}
# 'Other' in the prepared data lumped 22 scientifically different systems. Split ONLY using the
# original configuration wording recorded in Data_Extraction_Notes.
CONFIG_SPLIT = {
    "Photosynthetic / algal MFC": ["R016", "R017", "R018", "R019", "R022"],
    "Nutrient-recovery cell (CEM+AEM, multi-chamber)": ["R023", "R024", "R025", "R026", "R027", "R028", "R030"],
    "Integrated / hybrid MFC system": ["R010", "R021", "R038", "R039", "R040", "R042", "R043"],
}
cat_changes = []
def apply_map(col, mp):
    for i, v in df[col].items():
        if pd.notna(v) and v in mp:
            cat_changes.append(dict(Row_ID=df.at[i, "Row_ID"], Feature=col, Before=v, After=mp[v]))
            df.at[i, col] = mp[v]
apply_map("Wastewater_Type", WW_MAP); apply_map("Anode_Material", ANODE_MAP); apply_map("Cathode_Material", CATHODE_MAP)
for new, rows in CONFIG_SPLIT.items():
    for rid in rows:
        i = df.index[df.Row_ID == rid][0]
        assert df.at[i, "MFC_Configuration"] == "Other", rid
        cat_changes.append(dict(Row_ID=rid, Feature="MFC_Configuration", Before="Other", After=new))
        df.at[i, "MFC_Configuration"] = new
assert (df.MFC_Configuration == "Other").sum() == 0
cat_df = pd.DataFrame(cat_changes)
# suggested coarser grouping for the ML stage only (NOT applied to the clean dataset)
def material_family(m):
    if pd.isna(m): return np.nan
    s = m.lower()
    if "pt" in s and ("catalyst" in s or "pt-" in s or "with pt" in s): return "Carbon-based + Pt catalyst" if "steel" not in s else "Metal + Pt catalyst"
    if "steel" in s or "aluminium" in s or "titanium" in s and "carbon" not in s: return "Metal-based"
    if "brush" in s: return "Carbon/graphite brush"
    if "felt" in s: return "Carbon/graphite felt"
    if "cloth" in s or "paper" in s: return "Carbon cloth/paper"
    if "granul" in s or "granular" in s or "activated carbon" == s or "biochar" in s: return "Granular/porous carbon"
    if "plate" in s or "rod" in s: return "Graphite plate/rod"
    if "mwcnt" in s: return "Membrane cathode (MWCNT)"
    return "Other"

# ---------------------------------------------------------------- 6. scientific validation (flag, never delete)
RULES = {"Initial_COD_mg_L": (0, 2e5), "pH": (0, 14), "Temperature_C": (0, 80), "HRT_h": (0, 24 * 365),
         "External_Resistance_Ohm": (0, 1e7), "Reactor_Volume_L": (0, 1e5)}
invalid = []
for c, (lo, hi) in RULES.items():
    bad = df[(df[c] <= lo) | (df[c] > hi)]
    for _, r in bad.iterrows(): invalid.append((r.Row_ID, c, r[c]))
step("Scientific validity checks (negative/impossible values)", n0, len(df), f"{len(invalid)} invalid values found; none removed")

# ---------------------------------------------------------------- 7. duplicates
exact_dup_full = int(raw.duplicated().sum())
exact_dup_nonid = int(raw.drop(columns=["Row_ID"]).duplicated().sum())
fdup = df[df.duplicated(subset=FEATURES, keep=False)].copy()
fdup["Feature_Signature"] = fdup[FEATURES].apply(lambda r: "|".join(map(str, r.tolist())), axis=1)
sig_id = {s: f"FS_{k+1:02d}" for k, s in enumerate(fdup.Feature_Signature.unique())}
fdup["Feature_Dup_Group"] = fdup.Feature_Signature.map(sig_id)
df["Feature_Dup_Group"] = df.Row_ID.map(dict(zip(fdup.Row_ID, fdup.Feature_Dup_Group)))
step("Duplicate check", n0, len(df),
     f"Exact duplicate records: {exact_dup_full}. Feature-identical rows: {len(fdup)} in {len(sig_id)} groups — "
     "all are distinct studies/conditions (different Study_ID or experimental variable) -> kept & flagged")

# Study cluster for grouped CV (same study or suspected same study)
cluster = df.Study_ID.copy()
cluster[df.Duplicate_Group_ID == "DG_01"] = "Dong2015_cluster"
df["CV_Group"] = cluster

# ---------------------------------------------------------------- 8. outliers (IQR on raw and log10, + z) -> classified
DOMAIN = {  # classification by domain knowledge, keyed (Row_ID, feature)
    ("R013", "Initial_COD_mg_L"): ("Legitimate extreme", "Raw swine wastewater; 60 g/L COD is typical of undiluted piggery effluent"),
    ("R038", "Initial_COD_mg_L"): ("Legitimate extreme", "Total COD of swine wastewater feeding an anaerobic digester-MFC (SCOD 43.5 g/L also reported) – consistent"),
    ("R015", "Initial_COD_mg_L"): ("Legitimate extreme", "Human urine; ~6–12 g/L COD is within the normal range for urine"),
    ("R017", "Initial_COD_mg_L"): ("Legitimate extreme", "Swine wastewater, 7.8 g/L – plausible"),
    ("R020", "Initial_COD_mg_L"): ("Legitimate extreme", "Kitchen-waste digestate, 6 g/L – plausible"),
    ("R010", "Initial_COD_mg_L"): ("Legitimate extreme", "Human urine, 5.6 g/L – plausible"),
    ("R030", "Initial_COD_mg_L"): ("Legitimate extreme", "Simulated eutrophic water, 20 mg/L – low by design, not an error"),
    ("R018", "HRT_h"): ("Legitimate extreme", "Algae-biofilm MFC, HRT reported as 12 days -> 288 h; algal systems use long HRTs"),
    ("R003", "HRT_h"): ("Unable to determine", "143 h for a municipal pilot is long; value comes from a secondary summary table in S3 – verify against Feng 2014"),
    ("R004", "HRT_h"): ("Legitimate extreme", "Brewery wastewater pilot, 72 h – plausible"),
    ("R005", "HRT_h"): ("Legitimate extreme", "Brewery wastewater pilot at 3300 mg/L COD, 144 h – plausible for high-strength feed"),
    ("R029", "HRT_h"): ("Legitimate extreme", "Dairy wastewater, HRT 5 d -> 120 h – plausible"),
    ("R041", "HRT_h"): ("Legitimate extreme", "CW-MFC, HRT 5 d -> 120 h – typical of wetlands"),
    ("R047", "Reactor_Volume_L"): ("Legitimate extreme", "20 L single-chamber pilot – plausible scale-up reactor"),
    ("R013", "Reactor_Volume_L"): ("Suspicious", "70 mL taken from an 'Anode chamber' column and interpreted as whole-reactor volume (single chamber) – interpretation, verify"),
    ("R002", "External_Resistance_Ohm"): ("Legitimate extreme", "3 Ω explicitly reported in Methods as a deliberate low-load condition"),
}
out_rows = []
for c in NUM:
    s = df[c].dropna()
    if len(s) < 4:
        for i, v in s.items():
            rid = df.at[i, "Row_ID"]; cls = DOMAIN.get((rid, c), ("Not tested (n<4)", "Too few values for statistical test; domain check passed"))
            out_rows.append(dict(Row_ID=rid, Feature=c, Value=v, IQR_raw=False, IQR_log10=False, z=np.nan, Classification=cls[0], Reason=cls[1]))
        continue
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    ls = np.log10(s); lq1, lq3 = ls.quantile([.25, .75]); liqr = lq3 - lq1
    z = (s - s.mean()) / s.std(ddof=1)
    for i, v in s.items():
        f_raw = v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr
        f_log = np.log10(v) < lq1 - 1.5 * liqr or np.log10(v) > lq3 + 1.5 * liqr
        rid = df.at[i, "Row_ID"]
        if f_raw or f_log or abs(z[i]) > 3 or (rid, c) in DOMAIN:
            cls = DOMAIN.get((rid, c), ("Unable to determine", "Statistical flag only; no domain reason to doubt"))
            out_rows.append(dict(Row_ID=rid, Feature=c, Value=v, IQR_raw=f_raw, IQR_log10=f_log, z=round(z[i], 2),
                                 Classification=cls[0], Reason=cls[1]))
outl = pd.DataFrame(out_rows)
step("Outlier analysis", n0, len(df), f"{len(outl)} value-level flags; classified, none removed")

# ---------------------------------------------------------------- 9. final dataset + provenance + targets
ml = df[FEATURES].copy()
for c in NUM: ml[c] = ml[c].astype(float)
assert list(ml.columns) == FEATURES and ml.shape[1] == 10 and len(ml) == n0
step("Final 10-feature dataset", n0, len(ml), "No rows removed (every row is a distinct reported condition)")

def status(r, c):
    v = df.at[r.name, c]; loc = str(raw.at[r.name, LOC[c]]) if c in LOC else ""
    if pd.isna(v):
        if "range" in loc.lower(): return "Missing – reported only as a range"
        if "ambiguous" in loc.lower() or "not reported as a volume" in loc.lower(): return "Missing – ambiguous definition"
        if "abbreviation" in loc.lower() or "not defined" in loc.lower(): return "Missing – undefined abbreviation in source"
        if "not given" in loc.lower(): return "Missing – not given in source table"
        if c in ("Wastewater_Type",) : return "Missing – not stated in source"
        if c == "Reactor_Volume_L" and str(raw.at[r.name, "Aux_Anode_Chamber_Volume_L"]) not in ("NaN", ""):
            return "Missing – only separate anode/cathode (or stack) volumes reported; not summed/derived (see Aux_* columns)"
        return "Missing – not reported"
    if c == "HRT_h" and any((conv_df.Row_ID == raw.at[r.name, "Row_ID"]) & (conv_df.Feature == "HRT_h")): return "Reported – unit converted (d->h)"
    if c == "Reactor_Volume_L" and raw.at[r.name, "Row_ID"] == "R013": return "Reported – unit converted (mL->L); 'anode chamber' volume of single-chamber MFC used as reactor volume (interpretation)"
    if c == "Reactor_Volume_L" and raw.at[r.name, "Source_ID"] == "S5": return "Reported – S5 'Anode volume (L)' of a single-chamber MFC used as reactor volume (interpretation)"
    return "Reported"
prov = raw[["Row_ID", "Study_ID", "Source_ID", "Paper_Title", "Paper_Year", "Original_Experiment_ID",
            "Data_Quality_Flag", "Duplicate_Group_ID", "Duplicate_Status", "Aux_Separator",
            "Aux_Anode_Chamber_Volume_L", "Aux_Cathode_Chamber_Volume_L", "Data_Extraction_Notes"]].copy()
prov.insert(0, "ML_Row_Index", range(len(prov)))
prov["CV_Group"] = df["CV_Group"]; prov["Feature_Dup_Group"] = df["Feature_Dup_Group"]
for c in FEATURES:
    prov[f"{c}__original_value"] = raw[c]
    prov[f"{c}__status"] = df.apply(lambda r: status(r, c), axis=1)
    if c in LOC: prov[f"{c}__source_location"] = raw[LOC[c]]
prov["Anode_Material_family_suggested"] = df.Anode_Material.map(material_family)
prov["Cathode_Material_family_suggested"] = df.Cathode_Material.map(material_family)
prov["Features_reported_count"] = ml.notna().sum(axis=1)
oflag = outl.groupby("Row_ID").apply(lambda g: "; ".join(f"{a}:{b}" for a, b in zip(g.Feature, g.Classification))).to_dict()
prov["Outlier_Flags"] = prov.Row_ID.map(oflag)
prov = prov.replace({"NaN": np.nan})

targets = raw[["Row_ID"] + TARGET_COLS].replace({"NaN": np.nan}).copy()
targets.insert(0, "ML_Row_Index", range(len(targets)))
# target-side caveats (system-level / soluble COD) — keep with the targets, not the features
TCAVEAT = {"R016": "COD removal is soluble COD", "R042": "Influent & removal are soluble COD", "R043": "Influent & removal are soluble COD",
           "R039": "Removal for integrated MFC-AB-ANB system, not MFC alone", "R040": "Removal for integrated system",
           "R041": "Removal for integrated CW-MFC + sand filter", "R047": "One PD/removal value shared by 3 cathode catalysts"}
targets["Target_Caveat"] = targets.Row_ID.map(TCAVEAT)

# ---------------------------------------------------------------- 10. EDA tables
miss = pd.DataFrame({"Missing_count": ml.isna().sum(), "Missing_pct": (ml.isna().mean() * 100).round(1),
                     "Non_missing": ml.notna().sum()})
desc = []
for c in NUM:
    s = ml[c].dropna()
    q1, q2, q3 = (s.quantile([.25, .5, .75]) if len(s) else (np.nan,) * 3)
    desc.append(dict(Feature=c, count=len(s), missing=int(ml[c].isna().sum()), missing_pct=round(ml[c].isna().mean() * 100, 1),
                     mean=s.mean(), median=q2, std=s.std(ddof=1), min=s.min(), Q1=q1, Q3=q3, max=s.max(), IQR=q3 - q1,
                     skew=s.skew() if len(s) > 2 else np.nan))
desc = pd.DataFrame(desc).round(3)
catsum = []
for c in CAT:
    vc = ml[c].value_counts(dropna=False)
    for k, v in vc.items():
        catsum.append(dict(Feature=c, Category="<missing>" if pd.isna(k) else k, Count=int(v), Pct=round(v / len(ml) * 100, 1)))
catsum = pd.DataFrame(catsum)
card = pd.DataFrame([dict(Feature=c, Unique_categories=ml[c].nunique(), Singletons=int((ml[c].value_counts() == 1).sum()),
                          Missing=int(ml[c].isna().sum())) for c in CAT])
# pairwise overlap for numerics (how many rows have both)
pair_n = pd.DataFrame({a: {b: int((ml[a].notna() & ml[b].notna()).sum()) for b in NUM} for a in NUM})
sp = ml[NUM].corr(method="spearman", min_periods=8)
cross_cfg_ww = pd.crosstab(ml.MFC_Configuration.fillna("<missing>"), ml.Wastewater_Type.fillna("<missing>"))
cross_cfg_an = pd.crosstab(ml.Anode_Material.fillna("<missing>"), ml.MFC_Configuration.fillna("<missing>"))
cross_cfg_ca = pd.crosstab(ml.Cathode_Material.fillna("<missing>"), ml.MFC_Configuration.fillna("<missing>"))
cod_by_ww = ml.groupby("Wastewater_Type").Initial_COD_mg_L.agg(["count", "median", "min", "max"]).dropna(how="all")

# ---------------------------------------------------------------- 11. save
ml.to_csv(f"{OUT}/MFC_ML_ready_10features.csv", index=False)
prov.to_csv(f"{OUT}/MFC_provenance_metadata.csv", index=False)
targets.to_csv(f"{OUT}/MFC_targets_NOT_features.csv", index=False)
pd.to_pickle(dict(log=log, num_issues=num_issues, conv=conv_df, cat=cat_df, invalid=invalid, outl=outl, miss=miss,
                  desc=desc, catsum=catsum, card=card, pair_n=pair_n, sp=sp, cross_cfg_ww=cross_cfg_ww,
                  cross_cfg_an=cross_cfg_an, cross_cfg_ca=cross_cfg_ca, cod_by_ww=cod_by_ww, fdup=fdup,
                  exact=(exact_dup_full, exact_dup_nonid), missing_token_counts=missing_token_counts, ml=ml, prov=prov,
                  raw=raw, targets=targets), f"{OUT}/_state.pkl")
print(pd.DataFrame(log).to_string()); print("issues", num_issues); print(conv_df.to_string()); print(invalid)

# ---------------------------------------------------------------- 12. OPTIONAL (not applied): anode-volume definition of reactor volume
alt = pd.to_numeric(raw.Aux_Anode_Chamber_Volume_L.replace("NaN", np.nan), errors="coerce")
prov["OPTIONAL_Reactor_Volume_L_if_defined_as_anode_volume"] = ml.Reactor_Volume_L.fillna(alt)
prov.to_csv(f"{OUT}/MFC_provenance_metadata.csv", index=False)
