import numpy as np, pandas as pd, json
from mfc_model import Reactor
from calib import base   # literature scenario template
EG = pd.read_csv("out/MFC_Mode1_Electricity_Generation.csv"); WW = pd.read_csv("out/MFC_Mode2_Wastewater_Treatment.csv")
res = {}
# ---------- 1. literature anchors
def med(kw, n=40):
    p = dict(base, **kw); out = [Reactor(p, np.random.default_rng(s)).run() for s in range(n)]
    return {k: float(np.median([o[k] for o in out])) for k in ("Pmax", "OCV", "CE", "removal", "Rint")}
A = [
 ("Acetate, single-chamber, 4 cm spacing, Pt cathode", {}, "Pmax 720 mW/m2 (100 mM NaCl); OCV 795-798 mV", "Liu, Cheng & Logan 2005 (ES&T 39:5488; 39:658)"),
 ("Same, 2 cm spacing", {"Electrode_Spacing_cm": 2}, "Pmax 1210 mW/m2 (+68% vs 4 cm)", "Liu, Cheng & Logan 2005"),
 ("Same, higher conductivity (14 mS/cm)", {"Conductivity_mS_cm": 14}, "1330 mW/m2 at 400 mM NaCl (+85%)", "Liu, Cheng & Logan 2005"),
 ("Same, 20 °C instead of 30 °C", {"Temperature_C": 20}, "-9% power (32 to 20 °C)", "Liu, Cheng & Logan 2005"),
 ("Same, 1 cm spacing (O2 crossover)", {"Electrode_Spacing_cm": 1}, "power and CE fall vs 2 cm (811 to 423 mW/m2; CE 28 to 18%)", "Cheng, Liu & Logan 2006 (ES&T 40:2426)"),
 ("Domestic wastewater, brush anode, 2 cm, 1.2 mS/cm, continuous", dict(Substrate_Type="Domestic wastewater", Initial_COD_mg_L=300, Conductivity_mS_cm=1.2, Buffer_mM=4, Electrode_Spacing_cm=2, BOD5_COD_Ratio=0.5, HRT_h=12, Flow_Regime="CSTR", Anode_Material="Carbon brush"),
  "26-464 mW/m2; CE 12-27%; removal up to 80%", "Liu et al. 2004; Cheng et al. 2006; Ahn & Logan 2010"),
 ("Brewery+domestic WW, 4 °C, no-catalyst cathode", dict(Substrate_Type="Domestic wastewater", Initial_COD_mg_L=1200, Conductivity_mS_cm=1.5, Buffer_mM=5, BOD5_COD_Ratio=0.65, Temperature_C=4, Cathode_Material="Plain carbon cloth (no catalyst)", HRT_h=72),
  "8.1 mW/m2; 58% COD removal", "Larrosa-Guerrero et al. 2010 (Fuel 89:3985)"),
 ("Same at 35 °C", dict(Substrate_Type="Domestic wastewater", Initial_COD_mg_L=1200, Conductivity_mS_cm=1.5, Buffer_mM=5, BOD5_COD_Ratio=0.65, Temperature_C=35, Cathode_Material="Plain carbon cloth (no catalyst)", HRT_h=72),
  "92.8 mW/m2; 94% COD removal", "Larrosa-Guerrero et al. 2010"),
 ("Constructed wetland-MFC, synthetic WW, 25 cm spacing", dict(Substrate_Type="Synthetic wastewater", Initial_COD_mg_L=300, MFC_Configuration="Constructed wetland-MFC", Cathode_Material="Carbon felt (wetland surface)", Anode_Material="Granular graphite", Electrode_Spacing_cm=25, Conductivity_mS_cm=1.0, Buffer_mM=4, Reactor_Volume_L=30, Anode_Area_cm2=300, HRT_h=72, Flow_Regime="PFR", Temperature_C=22, BOD5_COD_Ratio=0.6, q_ne=12),
  "mostly 3-32 mW/m2; CE 0.06-10%; COD removal 61-99%", "Paucar & Sato 2022 review (Energies 15:6841)"),
]
rows = []
for name, kw, lit, src in A:
    m = med(kw)
    rows.append(dict(Scenario=name, Model_Pmax_mW_m2=round(m["Pmax"] * 1000), Model_OCV_mV=round(m["OCV"] * 1000), Model_CE_pct=round(m["CE"], 1),
                     Model_COD_Removal_pct=round(m["removal"], 1), Literature=lit, Source=src))
anch = pd.DataFrame(rows); print(anch.to_string())
# ammonia: Nam 2010 EC50 TAN 894 mg N/L (acetate, ~pH 7, 30 °C)
tans = [50, 250, 500, 894, 2000, 4000]
amm = [med(dict(Ammonium_N_mg_L=t), 15)["Pmax"] * 1000 for t in tans]
print("ammonia", dict(zip(tans, np.round(amm))))
# ---------- 2. physical-consistency checks on the datasets
chk = []
def c(name, ok, n): chk.append(dict(Check=name, Rows_violating=int(n), Pass=bool(ok)))
c("EG: OCV below 1100 mV (acetate/O2 thermodynamic limit)", (EG.OCV_mV < 1100).all(), (EG.OCV_mV >= 1100).sum())
c("EG: cell voltage below OCV", (EG.Cell_Voltage_mV < EG.OCV_mV * 1.05).all(), (EG.Cell_Voltage_mV >= EG.OCV_mV * 1.05).sum())
pv = EG.Cell_Voltage_mV / 1000 * EG.Current_Density_A_m2 * 1000
c("EG: P = V x j at the resistor (±12%, noise)", (abs(pv / EG.Power_Density_at_Rext_mW_m2 - 1) < 0.12).all(), (abs(pv / EG.Power_Density_at_Rext_mW_m2 - 1) >= 0.12).sum())
c("EG: power at Rext <= max power (+8% noise)", (EG.Power_Density_at_Rext_mW_m2 <= EG.Max_Power_Density_mW_m2 * 1.08).all(), (EG.Power_Density_at_Rext_mW_m2 > EG.Max_Power_Density_mW_m2 * 1.08).sum())
for nm, d in (("EG", EG), ("WWT", WW)):
    c(f"{nm}: 0 <= CE <= 92%", d.Coulombic_Efficiency_pct.between(0, 92).all(), (~d.Coulombic_Efficiency_pct.between(0, 92)).sum())
    c(f"{nm}: 0 <= COD removal < 100%", d.COD_Removal_pct.between(0, 99.9).all(), (~d.COD_Removal_pct.between(0, 99.9)).sum())
    c(f"{nm}: no negative values", (d.select_dtypes("number") >= 0).all().all(), (d.select_dtypes("number") < 0).sum().sum())
    c(f"{nm}: 5 <= pH <= 10, 8 <= T <= 45 °C", d.pH.between(5, 10).all() and d.Temperature_C.between(8, 45).all(), (~d.pH.between(5, 10) | ~d.Temperature_C.between(8, 45)).sum())
    c(f"{nm}: no exact duplicate rows", not d.drop(columns="Sample_ID").duplicated().any(), d.drop(columns="Sample_ID").duplicated().sum())
c("WWT: effluent COD <= influent COD", (WW.Effluent_COD_mg_L <= WW.Initial_COD_mg_L).all(), (WW.Effluent_COD_mg_L > WW.Initial_COD_mg_L).sum())
c("WWT: removal never exceeds biodegradable fraction (+noise)", (WW.COD_Removal_pct / 100 <= np.minimum(0.98, WW.BOD5_COD_Ratio / 0.68) + 0.06).all(),
  (WW.COD_Removal_pct / 100 > np.minimum(0.98, WW.BOD5_COD_Ratio / 0.68) + 0.06).sum())
chk = pd.DataFrame(chk); print(chk.to_string())
# ---------- 3. expected direction of relationships (Spearman)
dirs = [("EG", "Conductivity_mS_cm", "Max_Power_Density_mW_m2", "+", "lower ohmic loss"),
        ("EG", "Electrode_Spacing_cm", "Max_Power_Density_mW_m2", "-", "longer ion path"),
        ("EG", "External_Resistance_Ohm", "Coulombic_Efficiency_pct", "-", "high load starves the anode of current; methanogens win (Jung & Regan 2011)"),
        ("EG", "External_Resistance_Ohm", "Cell_Voltage_mV", "+", "Ohm's law / polarization"),
        ("EG", "Temperature_C", "Max_Power_Density_mW_m2", "+", "faster biofilm kinetics up to ~35 °C"),
        ("WWT", "HRT_h", "COD_Removal_pct", "+", "longer contact time"),
        ("WWT", "Organic_Loading_Rate_kg_m3_d", "COD_Removal_pct", "-", "overloading"),
        ("WWT", "BOD5_COD_Ratio", "COD_Removal_pct", "+", "more biodegradable"),
        ("WWT", "Ammonium_N_mg_L", "Coulombic_Efficiency_pct", "-", "free-ammonia inhibition of exoelectrogens"),
        ("WWT", "Electrode_Spacing_cm", "Power_Density_mW_m2", "-", "ohmic loss (wetlands)")]
dd = []
for m, x, y, e, why in dirs:
    d = EG if m == "EG" else WW; rho = d[[x, y]].corr("spearman").iloc[0, 1]
    dd.append(dict(Mode=m, Feature=x, Target=y, Expected=e, Spearman_rho=round(rho, 2), Matches=(rho > 0) == (e == "+"), Mechanism=why))
dd = pd.DataFrame(dd); print(dd.to_string())
# ---------- 4. learnability: grouped CV random forest
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
learn = []
for m, d, tg in (("EG", EG, ["Max_Power_Density_mW_m2", "Coulombic_Efficiency_pct", "COD_Removal_pct"]),
                 ("WWT", WW, ["COD_Removal_pct", "Effluent_COD_mg_L", "Coulombic_Efficiency_pct", "Power_Density_mW_m2"])):
    tcols = [c for c in d.columns if c in ("OCV_mV","Internal_Resistance_Ohm","Max_Power_Density_mW_m2","Max_Volumetric_Power_W_m3","Power_Density_at_Rext_mW_m2",
             "Cell_Voltage_mV","Current_Density_A_m2","Coulombic_Efficiency_pct","COD_Removal_pct","Effluent_COD_mg_L","COD_Removal_Rate_kg_m3_d","Power_Density_mW_m2","Normalized_Energy_Recovery_kWh_kgCOD")]
    X = pd.get_dummies(d.drop(columns=["Sample_ID"] + tcols), dtype=float)
    for t in tg:
        y = np.log10(d[t] + 1) if "Power" in t or "Effluent" in t else d[t]
        s = cross_val_score(RandomForestRegressor(300, random_state=0, n_jobs=-1), X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")
        learn.append(dict(Mode=m, Target=t + (" (log10)" if "Power" in t or "Effluent" in t else ""), RF_5fold_R2=round(s.mean(), 3), SD=round(s.std(), 3)))
learn = pd.DataFrame(learn); print(learn.to_string())
pd.to_pickle(dict(anch=anch, amm=dict(zip(tans, amm)), chk=chk, dirs=dd, learn=learn), "out/_validation.pkl")
