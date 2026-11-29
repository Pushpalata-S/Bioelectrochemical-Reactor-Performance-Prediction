# MFC Dataset — Cleaning, Standardisation & EDA Report

**Input:** `MFC_master_dataset.csv` (67 rows × 42 columns, prepared from sources S1–S5)
**Output:** `MFC_ML_ready_10features.csv` (67 rows × 10 columns) + provenance file + targets file
**Pipeline:** `clean_mfc.py` → `eda_figs.py` → `build_report_xlsx.py` (deterministic, re-runnable)
**Detailed tables:** `MFC_cleaning_report_tables.xlsx` (19 sheets)

> **Scope note.** Only the prepared CSV was attached; the five source PDFs were not. Every scientific decision below was made from the CSV's own source-location columns (table / row / column per value) and the extraction notes. Anything that would need the original paper to confirm is **flagged, not guessed**. Source S1 contributed no rows to the prepared dataset.

---

## Output files

| File | What it is | Goes into ML? |
|---|---|---|
| `MFC_ML_ready_10features.csv` | 67 × exactly 10 canonical features, physical units, no scaling/encoding/imputation | **Yes (X only)** |
| `MFC_provenance_metadata.csv` | Row_ID, study, source, paper, original value / status / source location **per feature**, duplicate & CV groups, outlier flags, suggested material families, optional volume column | No |
| `MFC_targets_NOT_features.csv` | COD removal, power density (all bases), qualifiers, target caveats | Target only (y) — never X |
| `MFC_cleaning_report_tables.xlsx` | All tables in this report, full length | — |
| `figures/01–05_*.png` | Missingness, distributions, category frequencies, COD–HRT, config × wastewater | — |

All three CSVs share the same row order: **row *i* of the ML file = `ML_Row_Index` *i* in the provenance and target files.** Join on that index, never on feature values.

---

## OUTPUT 2 — Feature mapping table

| Original feature | Source | Standardised feature | Orig. unit | Std unit | Transformation | Reason |
|---|---|---|---|---|---|---|
| Wastewater type (e.g. "Synthetic domestic wastewater", "Swine slurry", "raw sewage") | S2–S5 | `Wastewater_Type` | — | category | Kept; `Sewage` → `Sewage (raw)` | Same variable. Domestic / municipal / raw sewage / malt / brewery **not merged** |
| CODinfluent (mg/L), COD, COD-total, TCOD | S3 Table 1; S4 Tables 1–4 | `Initial_COD_mg_L` | mg/L | mg/L | Kept; 4 range-only values → NaN | Influent COD = initial COD. R042/R043 are *soluble* COD → flagged |
| Input rate COD (kg/m³·d) | S5 Table 1 | **Discarded** | kg/m³·d | — | — | Loading rate ≠ concentration; flow/volume not reported, so no valid conversion |
| Influent / wastewater pH | S4 Tables 1–2 | `pH` | — | — | Kept; 2 ranges → NaN | Ranges are not point observations |
| "Reactor maintained at 30 °C" | S3 Methods | `Temperature_C` | °C | °C | Kept | Reactor temperature; 15 °C *storage* temperature not used |
| HRT (h) | S3, S4, S2 | `HRT_h` | h | h | Kept | Same definition |
| HRT (days) | S4 (10 rows) | `HRT_h` | d | h | × 24 (11/11 re-verified) | Unit conversion |
| "t = 120 h of operation" | S4 Table 3 | **Discarded** | h | — | — | Batch time, not hydraulic retention time |
| External resistance (27 Ω, 3 Ω, 100 Ω) | S3 Methods; S2 | `External_Resistance_Ohm` | Ω | Ω | Kept | Fixed external load |
| Type / Structure of MFC | S3–S5 | `MFC_Configuration` | — | category | `Other` (19 rows) split into 3 classes | See categorical section |
| Anode chamber / "Andes type" | S3–S5 | `Anode_Material` | — | category | 4 synonym merges | Only identical materials merged |
| Cathode chamber / Cathode | S3–S5 | `Cathode_Material` | — | category | 9 naming harmonisations | Catalyst kept (scientifically meaningful) |
| Anode volume (L), single-chamber rows; "70 mL" | S5 Table 1; S4 Table 1 | `Reactor_Volume_L` | L, mL | L | 70 mL → 0.07 L | In a single-chamber MFC the anode chamber is the reactor (flagged as interpretation) |
| Separate anode / cathode chamber volumes | S4, S5 | **Not merged**, kept in provenance | L | — | Not summed | Anode-only, anode + cathode and stack totals are different definitions |
| Dimensions (φ4 × 33 cm), titles "90-liter", "45 L" | S3 | **Not derived** | cm, L | — | NaN | Geometric volume ≠ working volume |
| Separator / membrane | S3–S5 | Provenance only | — | — | — | Not an approved feature |
| COD removal, power density (+ units, basis, std versions, qualifiers) | S2–S5 | **Targets file** | %, mW/m², W/m³ | — | Moved unchanged | Outcomes; must not enter X |
| IDs, titles, source locations, notes, quality flag, duplicate IDs | prepared dataset | **Provenance file** | — | — | Moved | Traceability; must not enter X |

---

## OUTPUT 3 — Data cleaning report

**1. Missing values.** The tokens `NaN`, `Not reported`, `—`, `NR`, `N/D` and blank all became one NaN. The **reason** for each missing value is kept per cell in the provenance (`<feature>__status`):

* not reported
* reported only as a range
* undefined abbreviation (e.g. anode "GFB")
* ambiguous volume definition
* only separate chamber volumes given

No value was set to zero and nothing was imputed. The dataset has no true zeros.

**2. Duplicates.**

* There are **0 exact duplicate records**, with or without the Row_ID column.
* **5 rows (2 groups, `FS_01`, `FS_02`) have identical 10-feature values.** These are all S5 domestic-wastewater stacks with carbon-brush anodes, from **different papers**. They look identical only because COD, HRT and the other numbers were not reported. All were kept and flagged.
* **DG_01:** Dong 2015 appears in S3 (R004, R005) and probably again in S5 ref 19 (R054). These rows were kept because they cover different conditions and report different removal values. All three share one `CV_Group` so they can never fall into both train and test.
* **Same study, different conditions** (Sugioka 27 Ω vs 3 Ω; Shahid anode variants; Malaeb cathode variants; Tao single vs dual chamber): these are **independent conditions**, so they were kept.

**3. Unit conversion.** All conversions were re-derived from the extraction notes and checked by the script (sheet 3):

* 10 HRT values converted from days to hours (×24)
* 1 volume converted from mL to L (70 mL → 0.07 L)

No temperature, resistance or concentration conversions were needed. Every source value was already in the target unit.

**4. Data types.** The file is read as text, then parsed strictly. Numeric features are float64 and categorical features are strings. No ranges, `<`, `>`, `~` or `±` values remained in feature columns (0 parse issues). The ones the extractor had met were already set to NaN and documented.

**5. Categorical normalisation.** See Output 4.

**6. Numerical cleaning.** Values were not rounded, because they are kept exactly as reported. Note that 16.56 h (= 0.69 d × 24) carries more precision than the source did.

**7. Outliers.** 23 values were flagged by IQR (raw and log10), |z| > 3, or domain review. **None were removed.** See Output 5.

**8. Invalid values.** No negative, zero or physically impossible values were found. The bounds checked were:

* COD > 0
* 0 < pH ≤ 14
* 0 < T ≤ 80 °C
* HRT, R<sub>ext</sub> and volume > 0

**9. Derived values.** **None were applied.** One optional derivation is provided only in the provenance file: `OPTIONAL_Reactor_Volume_L_if_defined_as_anode_volume`. It would raise volume coverage from 8 to 35 rows **if** your professor agrees to define reactor volume as the anode (working) chamber volume. That decision belongs to you and your professor, not to me.

**10. Rows removed: 0.**

| Step | Rows before | Removed | Rows after | Reason |
|---|---:|---:|---:|---|
| Load prepared dataset | 67 | 0 | 67 | — |
| Missing-token harmonisation | 67 | 0 | 67 | cell-level only |
| Strict numeric parsing | 67 | 0 | 67 | 0 issues |
| Scientific validity checks | 67 | 0 | 67 | 0 invalid values |
| Duplicate check | 67 | 0 | 67 | 0 true duplicates; feature-identical rows are distinct studies |
| Outlier analysis | 67 | 0 | 67 | flagged, not deleted |
| **Final 10-feature dataset** | **67** | **0** | **67** | every row is a distinct reported condition |

Every row has at least 2 of the 10 features. Rows were not dropped for missing features, as you instructed. Whether to drop sparse rows is a per-target modelling decision (see Output 7).

---

## OUTPUT 4 — Data transformation report

```text
Units
  HRT:               days → hours (×24)       R007 R014 R018 R029 R031 R032 R035 R036 R041 R044  (10 rows)
  Reactor volume:    mL → L (÷1000)           R013 (70 mL → 0.07 L)
  COD, pH, T, Rext:  no conversion needed (already mg/L, –, °C, Ω)

Renamed / merged columns
  CODinfluent / COD / COD-total / TCOD  → Initial_COD_mg_L
  HRT (h) + HRT (days)                  → HRT_h
  Anode volume (single-chamber only)    → Reactor_Volume_L
  Structure of MFC / Type of MFC        → MFC_Configuration
  Andes type / Anode chamber            → Anode_Material
  Cathode chamber / Cathode             → Cathode_Material

Categorical normalisation
  Wastewater_Type   : Sewage → Sewage (raw)
  MFC_Configuration : Other (19 rows) → Photosynthetic / algal MFC (5)
                                       Nutrient-recovery cell (CEM+AEM, multi-chamber) (7)
                                       Integrated / hybrid MFC system (7)      → 0 'Other' remain
  Anode_Material    : 'Carbon cloth and graphite rod' + 'Graphite rod and carbon cloth' → Carbon cloth + graphite rod
                      Graphite granules → Granular graphite ; Biochar (waste wood-derived) → Biochar
  Cathode_Material  : AC + carbon black + PTFE on carbon cloth → Carbon cloth with activated carbon catalyst
                      Pt/C → Pt catalyst ; Graphite granules → Granular graphite
                      Stainless steel with AC → Stainless steel (form unspecified) with AC catalyst
                      'with and without Pt' → (± Pt, mixed conditions) ; MWCNT membranes renamed consistently

Derived values      : none applied (optional anode-volume column in provenance only)
Rounding            : none
Scaling / encoding  : none (by design)
```

**Deliberately NOT merged:**

* Graphite felt vs carbon felt vs graphite plate
* Carbon brush vs graphite brush (the source does not say they are the same)
* Carbon brush vs heat-treated or APTES-modified carbon brush (the modification is the experimental variable)
* Pt vs activated carbon vs MnO₂ cathode catalysts
* Malt vs brewery wastewater
* Domestic vs municipal wastewater vs raw sewage
* Huggins 2016 "Coors WWTP": kept as *Industrial*, because brewery is plausible but not stated
* Hiegemann 2016: wastewater type left as NaN, because the source only says "full-scale WWTP"

A coarser **material family** for each electrode is in the provenance file (e.g. *Carbon/graphite brush*, *Metal-based*, *Carbon-based + Pt catalyst*). It is a suggestion for rare-category handling at the ML stage and has **not** been applied to the clean data.

**Configuration split rationale.** The original "Other" class (19 rows) lumped together:

* algae-assisted MFCs (PMFC, APMFC, ABMFC, algal biofilm)
* three-compartment CEM + AEM nutrient-recovery cells (MNRC, MNRS, AMNRC, PNRC)
* MFCs coupled to other units (MFC–struvite–MFC, MFC–MBR, MFC + aerobic/anoxic bioreactors, AD–MFC, coupled dual MFCs, MFC inside an algal bioreactor)

These are physically different reactors. Each assignment is based on the original wording in the notes; Row_IDs are listed in sheet 4. If your professor prefers fewer classes, you can map them back to "Other" in one line at the ML stage.

---

## OUTPUT 5 — EDA report

**Overview.**

* **67 observations** from 60 studies, drawn from 4 sources (S3: 6 rows, S4: 38, S5: 20, S2: 3)
* **10 features:** 6 numerical, 4 categorical

**Missing values**

| Feature | Missing | % missing |
|---|---:|---:|
| Wastewater_Type | 1 | 1.5 |
| Cathode_Material | 4 | 6.0 |
| MFC_Configuration | 8 | 11.9 |
| Anode_Material | 8 | 11.9 |
| Initial_COD_mg_L | 34 | 50.7 |
| HRT_h | 43 | 64.2 |
| Reactor_Volume_L | 59 | 88.1 |
| pH | 64 | 95.5 |
| External_Resistance_Ohm | 64 | 95.5 |
| Temperature_C | 65 | 97.0 |

The missingness is **structured by source**, not random (figure 01). For example, S5 reports no COD, HRT, pH, temperature or resistance at all, and S4 reports almost no volumes. That makes the data *Missing Not At Random* with respect to source.

**Numerical summary**

| Feature | n | Mean | Median | SD | Min | Q1 | Q3 | Max | IQR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial_COD_mg_L | 33 | 5663.6 | 583.0 | 16105.9 | 20 | 322 | 2005.5 | 73828 | 1683.5 |
| pH | 3 | 6.76 | 6.30 | 0.80 | 6.30 | 6.30 | 6.99 | 7.68 | 0.69 |
| Temperature_C | 2 | 30.0 | 30.0 | 0 | 30 | 30 | 30 | 30 | 0 |
| HRT_h | 24 | 54.1 | 24.0 | 66.5 | 2.5 | 12.4 | 64.8 | 288 | 52.4 |
| External_Resistance_Ohm | 3 | 43.3 | 27.0 | 50.5 | 3 | 15 | 63.5 | 100 | 48.5 |
| Reactor_Volume_L | 8 | 5.52 | 2.75 | 6.67 | 0.07 | 1.45 | 6.78 | 20 | 5.32 |

COD is strongly right-skewed (skew 3.8; the mean is 10× the median), so use the median or log10 scale. pH, temperature and R<sub>ext</sub> have 2–3 values each and **cannot support any statistics**. Temperature is a single constant value (30 °C, from one study).

**Categorical summary** (full table in sheet 7)

* **Wastewater_Type: 15 categories.** The largest are Domestic (20), Synthetic (17), Swine (7) and Municipal (6). 7 categories occur only once.
* **MFC_Configuration: 8 categories.** In order: Stacked 12, Single-chamber 9, CW-MFC 9, Dual-chamber 8, Hybrid 7, Nutrient-recovery 7, Photosynthetic 5, Tubular 2. 8 rows are missing.
* **Anode_Material: 21 categories.** Carbon brush has 18 rows and graphite felt 8. **11 categories occur once.**
* **Cathode_Material: 22 categories.** Carbon cloth with Pt has 18 rows and plain carbon cloth 7. **10 categories occur once.**

**Outlier analysis** (sheet 9). Nothing was deleted.

| Row | Feature | Value | Flag | Classification | Why |
|---|---|---:|---|---|---|
| R038 | COD | 73 828 | IQR, log-IQR, z = 4.2 | Legitimate extreme | Swine wastewater feeding an anaerobic digester-MFC; SCOD 43.5 g/L is consistent |
| R013 | COD | 60 000 | IQR, log-IQR, z = 3.4 | Legitimate extreme | Raw piggery effluent |
| R015, R010 | COD | 11 876; 5 628 | IQR | Legitimate extreme | Human urine (normal range is roughly 6–12 g/L) |
| R017, R020 | COD | 7 786; 6 015 | IQR | Legitimate extreme | Swine wastewater; kitchen-waste digestate |
| R030 | COD | 20 | log-IQR | Legitimate extreme | Simulated eutrophic water; low by design |
| R018 | HRT | 288 h | IQR, z = 3.5 | Legitimate extreme | Algal-biofilm MFC run at a 12-day HRT |
| R005 | HRT | 144 h | IQR | Legitimate extreme | High-strength brewery feed (3300 mg/L) |
| R003 | HRT | 143 h | — | **Unable to determine** | Long for a municipal pilot; value comes from a secondary summary table, so check it against Feng 2014 |
| R047 | Volume | 20 L | IQR | Legitimate extreme | Pilot-scale single-chamber MFC |
| R013 | Volume | 0.07 L | log-IQR | **Suspicious** | Value taken from an "anode chamber" column and interpreted as the reactor volume |
| R002 | R<sub>ext</sub> | 3 Ω | domain | Legitimate extreme | Deliberate low-load condition stated in Methods |

No value was classified as a "probable measurement error".

**Relationships** (figures 04 and 05; sheets 12–17)

* **Initial COD vs HRT** is the only numeric pair with at least 10 joint observations (n = 19). Spearman ρ = 0.39, a weak positive relationship: higher-strength wastewaters tend to be run at longer HRT. This is an operating-practice pattern, not causation.
* **No other numeric pair can be assessed.** pH vs temperature, HRT vs volume, and R<sub>ext</sub> vs anything have 0–2 joint observations. Volume and COD co-occur in only **1 row**.
* **Configuration × wastewater** is heavily confounded with source:
  * Tubular = raw sewage only (one study)
  * Stacked = mostly domestic (S5)
  * CW-MFC and Nutrient-recovery = mostly synthetic (S4)

  A model could learn "which review the row came from" instead of reactor physics.
* **Anode/cathode material × configuration:** carbon brush with Pt or activated-carbon cathodes dominate Stacked and Single-chamber designs. Granular graphite and graphite plate appear only in CW-MFCs.
* **Multicollinearity:** this cannot be estimated, because the numerics barely co-occur. The real risk is categorical. Configuration, material and wastewater type travel together within studies, so after one-hot encoding many dummy columns will be near-duplicates.

---

## OUTPUT 6 — ML readiness check

```text
✓ Feature naming        exactly 10 columns, exact names (asserted in code)
✓ Unit consistency      all numerics in mg/L, –, °C, h, Ω, L; conversions re-verified
✓ Categorical standardisation   synonyms merged, distinctions preserved, no 'Other' bucket
✓ Duplicate check       0 true duplicates; feature-identical rows explained; CV_Group built
✓ Invalid values        none
✓ No fabrication        every number equals the source value or a verified unit conversion
✓ Leakage (structure)   targets & IDs physically separated from X
✗ Missing values        pH 96 %, T 97 %, Rext 96 %, volume 88 %, HRT 64 %, COD 51 %
✗ Sample size           67 rows / 60 studies; per target ~20–35 usable rows
⚠ Cardinality           21 anode, 22 cathode, 15 wastewater categories; 28 singleton categories
⚠ Outliers              legitimate but extreme (COD spans 3.5 orders of magnitude) → log-transform
⚠ Multicollinearity     not measurable numerically; strong categorical/study confounding
⚠ Class imbalance       any categorical target will have classes of 1–20 rows
⚠ Target consistency    COD removal mixes total vs soluble and MFC-only vs integrated systems;
                        power density mixes area- and volume-based values (never pool them)
→ More data             strongly recommended
```

**Verdict: the dataset is clean, consistent and traceable, but not yet ready for a reliable predictive model.** It works as a scientifically defensible base dataset. With the current coverage, only a small model on `Wastewater_Type`, `MFC_Configuration`, `Anode_Material`, `Cathode_Material`, `Initial_COD_mg_L` and `HRT_h` is realistic, and it is best treated as exploratory, not predictive.

pH, temperature and external resistance carry almost no information here (2–3 values each). In a model they would mainly act as "this row came from study X" indicators. I recommend keeping them in the clean dataset, as your schema requires, but **excluding them from model training** until more values are collected.

**Highest-value next data steps:**

1. Re-extract pH, temperature, R<sub>ext</sub>, volume and HRT from the **primary papers** cited in S4/S5. Reviews omit them; primary papers almost always report them.
2. Extract Sugioka's 4 other conditions (R27/R3 × HRT 3 h and 6 h); the notes say 6 conditions exist.
3. Agree with your professor on a single reactor-volume definition. Anode working volume would unlock 27 more values.
4. Resolve "GFB" (4 rows) and confirm the Dong 2015 / S5 ref 19 duplicate.

---

## OUTPUT 7 — Recommended ML preprocessing (later, inside the training pipeline)

1. **Choose one target and keep its definition consistent.** For example, COD removal (total COD, MFC-only rows) **or** area-based power density. Use `Target_Caveat` and `Power_Density_Basis` in the targets file. Then drop rows with a missing target, for that target only.
2. **Split with groups.** Use `GroupKFold` or a group-aware train/test split on `CV_Group` from the provenance file. Random splits would leak study-level information, because several rows come from the same paper. With n < 50, use repeated grouped CV (or leave-one-study-out) instead of a single hold-out set.
3. **Feature selection before imputation.** Drop features that are more than ~80 % missing (pH, temperature, R<sub>ext</sub>, and volume unless the anode-volume definition is adopted).
4. **Imputation (fitted on the training fold only):**
   * numerics: median, or KNN/iterative imputation
   * add a binary `<feature>_was_missing` indicator, because missingness carries information here (it tracks the source)
   * categoricals: a separate "Missing" category
5. **Transforms:** apply `log10` to COD, HRT and volume before scaling. Use a robust or standard scaler, fitted on the training fold, and only for scale-sensitive models (linear, SVR, kNN, ANN). Tree models need no scaling.
6. **Encoding:** one-hot encoding with `handle_unknown="ignore"`. First collapse rare categories (fewer than 3 rows) using the suggested material families, or use target encoding *inside* CV only.
7. **Models suited to n ≈ 30:** regularised linear models, shallow random forests or gradient boosting with strong regularisation, and Gaussian processes. Report CV mean ± SD and compare against a baseline that always predicts the mean.
8. **Wrap steps 3–6 in a scikit-learn `Pipeline` / `ColumnTransformer`** so nothing is fitted on test data.

---

## OUTPUT 8 — Reproducible pipeline

```text
Raw sources S1–S5 (PDF)
↓  manual extraction with table/row/column location per value  →  MFC_master_dataset.csv
Load as text (no auto type coercion)
↓
Feature identification & mapping (42 cols → 10 features | targets | provenance | discarded)
↓
Missing-token harmonisation (NaN / Not reported / — / NR / blank → NaN, reason kept)
↓
Strict numeric parsing (ranges, <, >, ~, ± → NaN + flag)
↓
Unit standardisation & re-verification (d→h ×24, mL→L ÷1000)
↓
Categorical standardisation (explicit synonym maps; split 'Other' by original wording)
↓
Scientific validation (physical bounds; flag, never delete)
↓
Duplicate analysis (exact, feature-level, cross-review) → CV_Group
↓
Outlier analysis (IQR raw + log10, |z|>3, domain classification)
↓
Split into X (10 features) | targets | provenance  (same row order)
↓
EDA (tables + 5 figures) → final audit (10 cols, 67 rows, values = source)
↓
[later] grouped CV → impute / log / encode / scale inside Pipeline → model
```

Run it with:

```text
python clean_mfc.py MFC_master_dataset.csv out
python eda_figs.py
python build_report_xlsx.py
```

---

## Final audit

* **Columns:** exactly 10, names identical to the specification. ✓
* **Rows:** 67. Each row is a distinct reported condition from a named study and table row. ✓
  * The file contains 3 *feature-identical* rows (FS_01/FS_02). They come from different papers and are identical only because of missing values. They are not accidental duplicates.
* **No fabricated values:** every non-missing number in the ML file equals the source CSV value, checked programmatically for all 6 numeric columns. ✓
* **Conversions:** 11 of 11 re-derived and correct. ✓
* **Leakage:** no target, ID or source column in X. ✓

---

## What I changed

*(plain-language summary for the project review)*

1. **Started from your prepared table** (67 experiments, 42 columns) and checked every column against where it came from in the papers.
2. **Sorted the 42 columns into four groups:**
   * the 10 approved features
   * outcome columns (COD removal, power density), moved to a separate "targets" file so the model can never see answers among its inputs
   * provenance columns (paper, table, notes), moved to a separate file for traceability
   * columns that look similar but mean something else, which I discarded. For example, "COD input rate" is a loading rate, not a concentration, and "120 h of operation" is batch time, not HRT.
3. **Made units consistent.** HRT reported in days was multiplied by 24, and one volume in mL was converted to litres. Every conversion was re-checked by the script.
4. **Cleaned category names without hiding real differences.** Pure spelling or word-order variants were merged (e.g. "graphite granules" = "granular graphite"). Different materials and wastewaters stayed separate: felt vs plate, brush vs modified brush, Pt vs activated-carbon cathodes, malt vs brewery. A vague "Other" reactor class covering 19 rows was split into three meaningful types, based on how each paper described its reactor.
5. **Did not invent anything.** Values reported only as ranges, undefined abbreviations and ambiguous volumes were left blank, and the reason was recorded. Nothing was imputed, scaled or encoded, so the dataset stays in real physical units.
6. **Removed no rows.** There were no true duplicates. Rows that look identical come from different papers. One study that probably appears in two reviews was kept and grouped, so it can't end up in both training and test data.
7. **Checked outliers scientifically.** Very high COD values (swine wastewater, urine) and long HRTs (algae and wetland systems) are real conditions, so they were kept. One volume interpretation was marked as suspicious, and one HRT value needs checking against the original paper.
8. **EDA finding:** the categorical features are well covered, but pH, temperature, external resistance and reactor volume are almost entirely missing in the source papers. The dataset is clean and traceable but too small and sparse for a strong model. The next step is to collect these values from the primary papers, then train with study-grouped cross-validation.
