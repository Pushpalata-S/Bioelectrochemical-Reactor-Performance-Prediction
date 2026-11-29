# Synthetic MFC datasets: how they were built and checked

Two datasets, 400 rows each, generated from a mechanistic MFC model calibrated to published experiments.

| File | Rows | Columns | Use |
|---|---:|---:|---|
| `MFC_Mode1_Electricity_Generation.csv` | 400 | 18 inputs + 9 outputs | Mode 1: predict power |
| `MFC_Mode2_Wastewater_Treatment.csv` | 400 | 19 inputs + 7 outputs | Mode 2: predict COD removal |
| `*_bacteria_diagnostics.csv` | 400 each | 10 | Hidden "bacteria state" per row, for explanation only |
| `MFC_synthetic_documentation.xlsx` | | 11 sheets | Data dictionary, equations, ranges, validation, references |
| `fig1_mechanisms.png`, `fig2_synthetic_vs_real.png` | | | Relationship curves; synthetic vs your real data |
| `mfc_model.py`, `generate.py` + check scripts | | | Re-generate everything: `python generate.py 400 2026 out` |


## Read this first

This is **simulated data**, not measured data. In your report and PPT, call it "literature-calibrated synthetic data" and keep it separate from the 67 real rows.

A model trained on it learns the equations in `mfc_model.py`. The R² you get on synthetic test data tells you how well the model learned those equations, not how well it predicts a real reactor.

The honest way to use it:

1. Train on the synthetic data.
2. Test on your real literature rows (the 55 COD-removal and 40 power-density values).

The section on ML use explains why this matters.


## The idea: simulate the reactor, don't randomise the numbers

Random numbers inside "realistic ranges" would not behave like a real MFC. Change the pH and nothing else would move.

So every row here is one virtual experiment:

1. **Pick the inputs the way a researcher would.** The wastewater type sets its own COD, pH, conductivity, ammonia and biodegradability. The reactor type sets its materials, spacing, volume and membrane. The resistor and HRT are chosen the way papers choose them (near the internal resistance, or the usual 1000 Ω; HRT from a realistic organic loading rate).
2. **Work out the bacteria's condition** from pH, temperature, ammonia and buffer.
3. **Work out the electricity**: polarization curve, then the current through the chosen resistor.
4. **Work out the COD removed**: electricity-producing bacteria plus competing bacteria, with a mass balance over the HRT.
5. **Add realistic scatter**: reactor-to-reactor biological variation (15 to 20 %) and measurement error (2 to 6 %).
6. **Discard dead reactors.** Runs where the biofilm would not establish are thrown out, because nobody publishes those. 15 runs were discarded for Mode 1 and 11 for Mode 2.

So when pH changes, the bacteria change, and power, COD removal and coulombic efficiency all follow through the same chain.


## How the bacteria respond (the "biology layer")

### pH

The activity of electricity-producing (exoelectrogenic) bacteria follows a bell-shaped cardinal pH model. It is zero at pH 5.0, best at about 7.3, and zero again at 10.

The biofilm is more acidic than the bulk liquid. Protons build up where the current is made. The model uses:

```text
pH_local = pH_bulk - 0.9 · j/(j+1.5) / (1 + Buffer_mM/20)
```

This explains two real effects:

- A high current with a weak buffer can push the anode down toward pH 6. Franks et al. (2009) measured 6.1 at the anode against about 7 in the bulk liquid.
- Adding phosphate buffer raises power.

Competing bacteria (fermenters, methanogens, aerobes) have their own, wider pH curve. That is why coulombic efficiency (CE) also shifts with pH.

### Temperature

Temperature uses a cardinal temperature model: best at 35 °C, falling slowly toward 5 °C, and crashing above 45 °C. Conductivity also rises by 2 % per °C, so warm reactors lose less voltage to ohmic resistance.

### Ammonia (where pH and temperature meet)

Only free NH₃ is toxic, and the free fraction rises with pH and temperature (Anthonisen equation). Half-inhibition is set at 10 mg N/L free NH₃ (Nam et al. 2010).

This means the same 2000 mg/L of ammonia can be mild at pH 6.8 and close to lethal at pH 8.2. See panel 5 of fig1. Swine wastewater and landfill leachate get a tolerance factor of 3, because their inocula are usually acclimated (this factor is an assumption).

### Oxygen leaking to the anode

In air-cathode cells with electrodes closer than about 1.5 cm, oxygen reaches the anode. This lowers the anode activity, the OCV and the CE, as Cheng et al. (2006) found at 1 cm spacing.


## Electricity and COD (the "engineering layer")

The voltage follows the standard loss breakdown:

```text
V = OCV − anode activation − cathode activation − j·(spacing/conductivity + membrane) − concentration loss − pH-split loss (membranes)
```

- **Anode limiting current:** max current of the anode material × fraction of the COD that exoelectrogens can use × f(pH) × f(T) × f(NH₃) × f(O₂) × Monod term S/(Ks+S).
- **Cathode:** the catalyst sets the OCV offset and the reaction loss, in the order Pt ≈ activated carbon > MnO₂ > biocathode > plain carbon. Dual-chamber aqueous cathodes are also limited by dissolved oxygen.
- **COD removed by current:** Faraday's law, 8 g COD per mole of electrons.
- **COD removed by other bacteria:** Monod kinetics with their own pH, temperature and ammonia responses. Air cathodes add an aerobic term.
- **Mass balance:** CSTR equation for continuous reactors; integrated over time for batch and plug-flow reactors.
- **Non-biodegradable COD** (from the BOD₅/COD ratio) is never removed. Mature landfill leachate therefore stays low whatever the HRT.

All equations are listed with their sources in sheet 2 of the workbook.


## How the two modes differ

| | Mode 1: electricity generation | Mode 2: wastewater treatment |
|---|---|---|
| Substrates | Mostly acetate, glucose, synthetic (60 %); some real wastewater | Real wastewater (~84 %): domestic, brewery, food, dairy, swine, leachate |
| Reactors | Lab single/dual chamber, tubular, small stacks | Also pilot stacks (up to 250 L) and constructed wetland-MFCs (25 %) |
| Operation | ~78 % fed-batch | ~90 % continuous |
| Buffer | Phosphate buffer common; 30 % of real wastewaters amended | Natural alkalinity only |
| Designed studies | 20 % pH sweeps (5 to 10), 25 % temperature sweeps (8 to 45 °C) | 10 % pH, 15 % temperature sweeps |
| Main target | Max_Power_Density_mW_m2 | COD_Removal_pct / Effluent_COD_mg_L |
| Other targets | OCV, internal resistance, volumetric power, power/voltage/current at Rext, CE, COD removal | Removal rate, CE, power, voltage, energy recovery (kWh/kg COD) |

### New input features

You had 10 features. Each dataset now has 18 to 19 inputs, and none of them are missing:

- Operation_Mode
- Buffer_mM
- Conductivity_mS_cm
- Ammonium_N_mg_L
- BOD5_COD_Ratio
- Separator
- Electrode_Spacing_cm
- Anode_Area_cm2
- Organic_Loading_Rate (Mode 2 only)

pH, temperature and external resistance are now filled in every row. These are the three columns that were 95 to 97 % empty in the literature dataset.


## Checks: is the data believable?

### 1. Compared with published experiments (same conditions put into the model)

| Scenario | Model | Literature |
|---|---|---|
| Acetate, single chamber, 4 cm, Pt | 1136 mW/m², OCV 792 mV | 720 mW/m², OCV 795 to 798 mV (Liu et al. 2005) |
| 4 → 2 cm spacing | +32 % power | +68 % |
| Conductivity doubled | +40 % | +85 % (100 → 400 mM NaCl) |
| 30 → 20 °C | −23 % | −9 % (acetate); Q10 1.6 for wastewater (Larrosa-Guerrero 2010) |
| 2 → 1 cm spacing | power and CE both fall | both fall (Cheng et al. 2006) |
| Domestic wastewater, continuous | 236 mW/m², CE 33 %, removal 53 % | 26 to 464 mW/m², CE 12 to 27 %, up to 80 % |
| Wastewater at 4 °C / 35 °C | 34 / 138 mW/m²; removal 54 / 96 % | 8 / 93 mW/m²; removal 58 / 94 % |
| Constructed wetland-MFC | 22 mW/m², CE 0.1 %, removal 88 % | 3 to 32 mW/m², CE 0.06 to 10 %, removal 61 to 99 % |
| Ammonia 500 → 4000 mg N/L | −57 % power | −60 % (Nam et al. 2010) |

The trend and the order of magnitude match in every case. Exact values do not always match:

- Acetate power is somewhat higher than in that one paper. It still sits inside the 600 to 1600 mW/m² usually reported.
- The model is less temperature-sensitive than Larrosa-Guerrero's reactor and more sensitive than Liu's. Those two papers disagree with each other, and the model sits between them.
- CE for domestic wastewater is a little high.

### 2. Physics rules

All 16 checks passed. Every row in both datasets obeys these rules:

- OCV is below the thermodynamic limit.
- Cell voltage is below OCV.
- Power = V × j.
- Power at the resistor is never above max power.
- CE is between 0 and 92 %.
- Effluent COD is never above influent COD.
- Removal never exceeds the biodegradable fraction.
- No negative values.
- No duplicate rows.

### 3. Directions of the relationships

All 10 expected directions appear in the data:

- Conductivity → power: +
- Electrode spacing → power: −
- External resistance → CE: −
- HRT → removal: +
- Organic loading rate → removal: −
- BOD/COD → removal: +

The full list is in sheet 6.

### 4. Synthetic vs your real data (fig2)

Your 40 real power values (0.1 to 6119 mW/m², median 154) fall inside the synthetic range.

Real COD removal is skewed high (median 83 %), while synthetic Mode 2 has a median near 62 %. Published papers mostly report reactors that worked well. The synthetic set also includes overloaded and short-HRT runs.

### 5. Can a model learn it?

A random forest with 5-fold cross-validation gets these R² values. They are realistic, not perfect, because the biological scatter cannot be predicted:

| Target | R² |
|---|---:|
| Mode 1 max power (log) | 0.75 |
| Mode 1 CE | 0.73 |
| Mode 2 COD removal | 0.88 |
| Mode 2 effluent COD (log) | 0.87 |
| Mode 2 CE | 0.61 |


## Using it for ML without fooling yourself

1. **Predict one target per model.** Use Max_Power_Density (log10) for Mode 1 and COD_Removal_pct for Mode 2. Do not feed other output columns in as inputs: voltage, current, CE and internal resistance are outputs. Using one to predict another is leakage.
2. **Do not use the diagnostics files as inputs.** They are the model's hidden bacteria state, kept for explanation and for plots like "power vs biofilm activity".
3. **Train on synthetic, test on real.** Map your real 67 rows onto the shared columns and use them as the external test set. That number is the one to quote as real-world performance.
4. **Optional, more advanced:** pre-train on synthetic data and fine-tune on real data, or use synthetic rows only to fill gaps in the real data. Always report which data each number comes from.
5. **Keep the seed.** `generate.py 400 2026` reproduces these exact files. A different seed gives a new, equally valid sample.


## Limitations to state in the report

- Some parameters are assumptions, not measured constants. They are marked "assumed" in sheet 2: the pH and temperature cardinal limits, Ks for real wastewaters, the max current per anode material, and the ammonia acclimation factor. They were tuned so the outputs land in published ranges.
- The model treats one steady biofilm. It does not model start-up, biofilm ageing, cathode fouling over months, or voltage reversal in stacks.
- Real papers have missing values and inconsistent reporting. This data has neither, so it is cleaner than reality.


## References used for calibration

Liu, Cheng & Logan 2005 (ES&T 39:5488 and 39:658) · Cheng, Liu & Logan 2006 (ES&T 40:2426) · Liu, Ramnarayanan & Logan 2004 (ES&T 38:2281) · Ahn & Logan 2010 (Bioresour Technol 101:469) · Larrosa-Guerrero et al. 2010 (Fuel 89:3985) · He et al. 2008 (Bioelectrochemistry 74:78) · Franks et al. 2009 (Energy Environ Sci 2:113) · Nam, Kim & Shin 2010 (J Power Sources 195:6428) · Jung & Regan 2011 (Appl Environ Microbiol 77:564) · Aelterman et al. 2008 (Bioresour Technol 99:8895) · Zhang et al. 2014 (ES&T 48:2075) · Deng et al. 2010 (J Power Sources 195:1171) · Rossi et al. 2021 (ACS Sustain Chem Eng 9:2946) · Paucar & Sato 2022 (Energies 15:6841) · Pant et al. 2010 (Bioresour Technol 101:1533) · Anthonisen et al. 1976 · Rosso et al. 1993, 1995.

Links are in sheet 11 of the workbook.
