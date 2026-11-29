"""
Generate two literature-calibrated synthetic MFC datasets:
  Mode 1  Electricity generation (EG)  - lab reactors tuned for power
  Mode 2  Wastewater treatment (WWT)   - real wastewaters, continuous / pilot / wetland systems
Inputs are sampled with realistic correlations (wastewater type sets COD, pH, conductivity,
ammonia, biodegradability; configuration sets materials, spacing, volume, separator).
Outputs come from mfc_model.Reactor (physics + bacteria kinetics) plus measurement noise.
Usage: python generate.py <n_rows_per_mode> <seed> <out_dir>
"""
import sys, os, numpy as np, pandas as pd
from mfc_model import Reactor

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
OUT = sys.argv[3] if len(sys.argv) > 3 else "out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
pick = lambda d: rng.choice(list(d), p=np.array(list(d.values())) / sum(d.values()))
def lu(a, b): return float(np.exp(rng.uniform(np.log(a), np.log(b))))      # log-uniform
def tri(a, m, b): return float(rng.triangular(a, m, b))

# ---------------- wastewater property ranges (typical literature ranges; see report table)
WW = {  # COD (mg/L), natural pH, conductivity mS/cm, buffer/alkalinity mM, NH4-N mg/L, BOD5/COD
 "Acetate (synthetic)":        dict(cod=(300, 2000), ph=(6.8, 7.2), cond=None, buf=None, nh4=(20, 80), bod=(0.72, 0.85)),
 "Glucose (synthetic)":        dict(cod=(300, 2500), ph=(6.8, 7.2), cond=None, buf=None, nh4=(20, 80), bod=(0.65, 0.80)),
 "Synthetic wastewater":       dict(cod=(200, 1500), ph=(6.8, 7.5), cond=None, buf=None, nh4=(20, 60), bod=(0.55, 0.75)),
 "Domestic wastewater":        dict(cod=(150, 800), ph=(6.8, 7.8), cond=(0.8, 1.6), buf=(3, 7), nh4=(25, 60), bod=(0.40, 0.60)),
 "Brewery wastewater":         dict(cod=(1000, 5000), ph=(5.0, 7.5), cond=(1.5, 4.0), buf=(4, 15), nh4=(10, 40), bod=(0.55, 0.75)),
 "Food processing wastewater": dict(cod=(1000, 6000), ph=(5.0, 7.2), cond=(2.0, 5.0), buf=(5, 20), nh4=(20, 80), bod=(0.50, 0.70)),
 "Dairy wastewater":           dict(cod=(1500, 6000), ph=(6.0, 8.5), cond=(2.0, 6.0), buf=(10, 30), nh4=(30, 120), bod=(0.45, 0.70)),
 "Swine wastewater":           dict(cod=(1500, 10000), ph=(7.0, 8.5), cond=(5.0, 15.0), buf=(30, 80), nh4=(400, 2500), bod=(0.30, 0.55)),
 "Landfill leachate":          dict(cod=(1000, 8000), ph=(7.5, 8.8), cond=(8.0, 25.0), buf=(40, 100), nh4=(400, 2500), bod=(0.05, 0.40)),
}
CFG = {  # anode, cathode, separator mixes; spacing cm; volume L; specific area m2/m3; q_ne (mg COD/L/h)
 "Single-chamber air-cathode": dict(an={"Carbon brush": 40, "Carbon cloth": 25, "Graphite felt": 12, "Carbon felt": 8, "Carbon paper": 10, "Stainless steel mesh": 5},
     ca={"Activated carbon air cathode": 35, "Carbon cloth with Pt catalyst": 35, "Carbon cloth with MnO2 catalyst": 15, "Plain carbon cloth (no catalyst)": 10, "Biocathode (carbon felt)": 5},
     sep={"No separator": 75, "J-cloth": 25}, d=(1.0, 4.0), q=8),
 "Dual-chamber": dict(an={"Graphite plate": 30, "Carbon cloth": 25, "Graphite felt": 25, "Carbon paper": 10, "Carbon felt": 10},
     ca={"Graphite plate (aqueous O2)": 35, "Carbon cloth with Pt catalyst": 30, "Plain carbon cloth (no catalyst)": 20, "Biocathode (carbon felt)": 15},
     sep={"Nafion 117": 60, "CEM": 30, "AEM": 10}, d=(4.0, 15.0), q=9),
 "Tubular": dict(an={"Graphite felt": 50, "Granular graphite": 30, "Carbon brush": 20},
     ca={"Activated carbon air cathode": 40, "Carbon cloth with Pt catalyst": 25, "Carbon cloth with MnO2 catalyst": 15, "Biocathode (carbon felt)": 20},
     sep={"CEM": 40, "AEM": 30, "J-cloth": 30}, d=(0.5, 3.0), q=8),
 "Stacked air-cathode": dict(an={"Carbon brush": 60, "Graphite felt": 25, "Carbon felt": 15},
     ca={"Activated carbon air cathode": 55, "Carbon cloth with Pt catalyst": 20, "Carbon cloth with MnO2 catalyst": 15, "Plain carbon cloth (no catalyst)": 10},
     sep={"No separator": 60, "J-cloth": 40}, d=(1.0, 3.0), q=8),
 "Constructed wetland-MFC": dict(an={"Granular graphite": 50, "Graphite felt": 25, "Carbon felt": 25},
     ca={"Carbon felt (wetland surface)": 60, "Activated carbon air cathode": 20, "Plain carbon cloth (no catalyst)": 20},
     sep={"No separator": 80, "J-cloth": 20}, d=(10.0, 40.0), q=12),
}
RES = np.array([1, 2.2, 4.7, 10, 22, 33, 47, 68, 100, 150, 220, 330, 470, 680, 1000, 2200, 4700])

def sample(mode):
    p = {}
    if mode == "EG":
        sub = pick({"Acetate (synthetic)": 30, "Glucose (synthetic)": 15, "Synthetic wastewater": 15, "Domestic wastewater": 12,
                    "Brewery wastewater": 8, "Food processing wastewater": 7, "Dairy wastewater": 5, "Swine wastewater": 4, "Landfill leachate": 4})
        cfg = pick({"Single-chamber air-cathode": 50, "Dual-chamber": 25, "Tubular": 10, "Stacked air-cathode": 15})
        batch = rng.random() < 0.80
    else:
        sub = pick({"Domestic wastewater": 30, "Synthetic wastewater": 12, "Brewery wastewater": 12, "Food processing wastewater": 10,
                    "Dairy wastewater": 10, "Swine wastewater": 13, "Landfill leachate": 9, "Glucose (synthetic)": 4})
        cfg = pick({"Single-chamber air-cathode": 25, "Dual-chamber": 15, "Tubular": 15, "Stacked air-cathode": 20, "Constructed wetland-MFC": 25})
        batch = rng.random() < 0.15 and cfg != "Constructed wetland-MFC"
    w, c = WW[sub], CFG[cfg]
    synthetic = w["cond"] is None
    p["Substrate_Type"] = sub; p["MFC_Configuration"] = cfg
    p["Operation_Mode"] = "Batch" if batch else "Continuous"
    p["Flow_Regime"] = "Batch" if batch else ("PFR" if cfg in ("Tubular", "Constructed wetland-MFC") else "CSTR")
    # wastewater chemistry
    p["Initial_COD_mg_L"] = round(lu(*w["cod"]))
    if synthetic:
        p["Buffer_mM"] = float(rng.choice([0, 5, 10, 25, 50, 50, 50, 100]))
        nacl = float(rng.choice([0, 0, 0, 50, 100, 200]))  # some ionic-strength studies
        p["Conductivity_mS_cm"] = round((0.6 + 0.125 * p["Buffer_mM"] + 0.105 * nacl) * rng.lognormal(0, 0.05), 2)
        ph_nat = tri(w["ph"][0], np.mean(w["ph"]), w["ph"][1])
    else:
        p["Buffer_mM"] = round(lu(*w["buf"]), 1)
        p["Conductivity_mS_cm"] = round(lu(*w["cond"]), 2)
        if mode == "EG" and rng.random() < 0.30:          # wastewater amended with phosphate buffer
            p["Buffer_mM"] += 50; p["Conductivity_mS_cm"] = round(p["Conductivity_mS_cm"] + 6.3, 2)
        ph_nat = rng.uniform(*w["ph"])
    # pH: buffered/controlled studies vs natural; dedicated pH-effect studies sweep 5-10
    if rng.random() < (0.20 if mode == "EG" else 0.10):
        p["pH"] = round(rng.uniform(5.0, 10.0), 1)
    else:
        p["pH"] = round(7.0 + (ph_nat - 7.0) * (0.3 if p["Buffer_mM"] >= 25 else 1.0) + rng.normal(0, 0.1), 1)
    p["Ammonium_N_mg_L"] = round(lu(*w["nh4"]), 1)
    p["BOD5_COD_Ratio"] = round(rng.uniform(*w["bod"]), 2)
    # temperature: controlled lab vs ambient; dedicated temperature studies
    if cfg == "Constructed wetland-MFC":
        p["Temperature_C"] = round(rng.uniform(8, 33) * 2) / 2
    elif rng.random() < (0.25 if mode == "EG" else 0.15):
        p["Temperature_C"] = round(rng.uniform(8, 45) * 2) / 2
    else:
        p["Temperature_C"] = float(rng.choice([20, 22, 25, 25, 28, 30, 30, 30, 32, 35]) + round(rng.normal(0, 0.5) * 2) / 2)
    # design
    p["Anode_Material"] = pick(c["an"]); p["Cathode_Material"] = pick(c["ca"]); p["Separator"] = pick(c["sep"])
    p["Electrode_Spacing_cm"] = round(rng.uniform(*c["d"]), 1)
    if mode == "EG":
        vol = {"Single-chamber air-cathode": (0.028, 0.5), "Dual-chamber": (0.1, 1.0), "Tubular": (0.2, 4), "Stacked air-cathode": (0.5, 20)}[cfg]
    else:
        vol = {"Single-chamber air-cathode": (0.1, 2.0), "Dual-chamber": (0.25, 2.0), "Tubular": (0.5, 20), "Stacked air-cathode": (5, 250), "Constructed wetland-MFC": (10, 300)}[cfg]
    p["Reactor_Volume_L"] = round(lu(*vol), 3)
    a_spec = {"Single-chamber air-cathode": (15, 35), "Dual-chamber": (6, 20), "Tubular": (15, 40), "Stacked air-cathode": (10, 30), "Constructed wetland-MFC": (2, 8)}[cfg]
    if cfg != "Constructed wetland-MFC" and p["Reactor_Volume_L"] > 20:   # scale-up: more spacing
        p["Electrode_Spacing_cm"] = round(p["Electrode_Spacing_cm"] * 1.5, 1)
    p["Anode_Area_cm2"] = round(rng.uniform(*a_spec) * p["Reactor_Volume_L"] * 10, 1)
    # external resistance: chosen relative to expected internal resistance (common practice) or fixed 1000 ohm
    A = p["Anode_Area_cm2"] * 1e-4
    rint_est = (0.12 + (p["Electrode_Spacing_cm"] / 100) / (p["Conductivity_mS_cm"] * 0.1)) / A
    if mode == "EG" and rng.random() < 0.3 and p["Reactor_Volume_L"] < 2:
        p["External_Resistance_Ohm"] = 1000.0                      # the classic fixed lab load
    elif mode == "WWT" and rng.random() < 0.4 and p["Reactor_Volume_L"] < 5:
        p["External_Resistance_Ohm"] = float(rng.choice([100, 470, 1000, 1000]))
    else:
        target = rint_est * rng.lognormal(0, 0.9 if mode == "EG" else 0.6)
        p["External_Resistance_Ohm"] = float(RES[np.argmin(abs(np.log(RES) - np.log(target)))])
    # HRT / cycle time from a realistic organic loading rate (kg COD/m3/d)
    if batch:
        p["HRT_h"] = float(np.clip(round(p["Initial_COD_mg_L"] / rng.uniform(8, 30) / 6) * 6, 24, 168))
    else:
        olr = {"Constructed wetland-MFC": (0.02, 0.4), "Stacked air-cathode": (0.2, 3), "Tubular": (0.2, 3)}.get(cfg, (0.3, 5))
        olr = lu(*olr) if mode == "WWT" else lu(0.5, 6)
        p["HRT_h"] = float(np.clip(round(p["Initial_COD_mg_L"] * 24 / (olr * 1000) * 2) / 2, 2, 240))
    p["q_ne"] = c["q"]
    return p

def noisy(x, rel): return float(x * (1 + rng.normal(0, rel)))

rejected = {}
def build(mode, n):
    rows, diag = [], []
    while len(rows) < n:
        p = sample(mode)
        try:
            r = Reactor(p, rng).run()
        except Exception as e:
            continue
        # a reactor whose biofilm never establishes (activity ~0) would not be published as a data point
        if r["diag"]["Biofilm_Activity_Index"] < 0.05 or r["Pmax"] < 1e-3:
            rejected[mode] = rejected.get(mode, 0) + 1
            continue
        A, V = r["A"], r["V_L"]
        base = {k: v for k, v in p.items() if k not in ("q_ne", "Flow_Regime")}
        if mode == "EG":
            pmax = noisy(r["Pmax"] * 1000, 0.04)
            out = dict(OCV_mV=round(noisy(r["OCV"] * 1000, 0.015)),
                       Internal_Resistance_Ohm=round(noisy(r["Rint"], 0.05), 1),
                       Max_Power_Density_mW_m2=round(pmax, 2),
                       Max_Volumetric_Power_W_m3=round(pmax / 1000 * A / (V / 1000), 3),
                       Power_Density_at_Rext_mW_m2=None,
                       Cell_Voltage_mV=round(noisy(r["V_rext"] * 1000, 0.02), 1),
                       Current_Density_A_m2=round(noisy(r["j_rext"], 0.03), 4),
                       Coulombic_Efficiency_pct=round(float(np.clip(noisy(r["CE"], 0.06), 0, 92)), 1),
                       COD_Removal_pct=None)
            out["Power_Density_at_Rext_mW_m2"] = round(out["Cell_Voltage_mV"] * out["Current_Density_A_m2"], 2)  # P = V x j
            if out["Power_Density_at_Rext_mW_m2"] > out["Max_Power_Density_mW_m2"]:            # max power is a maximum
                out["Max_Power_Density_mW_m2"] = out["Power_Density_at_Rext_mW_m2"]
                out["Max_Volumetric_Power_W_m3"] = round(out["Max_Power_Density_mW_m2"] / 1000 * A / (V / 1000), 3)
            out["COD_Removal_pct"] = round(float(np.clip(noisy(r["removal"], 0.04), 0, 99.5)), 1)
        else:
            s_nb = (1 - min(0.98, p["BOD5_COD_Ratio"] / 0.68)) * p["Initial_COD_mg_L"]
            eff = max(noisy(r["S_eff"], 0.05), s_nb, 1.0)   # cannot remove non-biodegradable COD
            S0 = p["Initial_COD_mg_L"]; rem = float(np.clip(100 * (S0 - eff) / S0, 0, 99.5)); eff = S0 * (1 - rem / 100)
            p_avg = r["P_op"]                                     # W/m2 averaged over residence time
            dcod_kg = (S0 - eff) * V / 1e6
            ner = (p_avg * A * p["HRT_h"] / 1000) / dcod_kg if dcod_kg > 0 else 0.0   # kWh/kg COD
            out = dict(Organic_Loading_Rate_kg_m3_d=None,
                       Effluent_COD_mg_L=round(eff, 1), COD_Removal_pct=round(rem, 1),
                       COD_Removal_Rate_kg_m3_d=round((S0 - eff) * 24 / p["HRT_h"] / 1000, 3),
                       Coulombic_Efficiency_pct=round(float(np.clip(noisy(r["CE"], 0.06), 0, 92)), 2),
                       Power_Density_mW_m2=round(noisy(p_avg * 1000, 0.04), 3),
                       Cell_Voltage_mV=round(noisy(r["V_op"] * 1000, 0.02), 1),
                       Normalized_Energy_Recovery_kWh_kgCOD=round(noisy(ner, 0.04), 4))
            base["Organic_Loading_Rate_kg_m3_d"] = round(S0 * 24 / p["HRT_h"] / 1000, 3)   # input-side, derived from inputs
            out.pop("Organic_Loading_Rate_kg_m3_d")
        rows.append({**base, **out})
        diag.append({k: round(float(v), 4) for k, v in r["diag"].items()})
    df = pd.DataFrame(rows); dg = pd.DataFrame(diag)
    df.insert(0, "Sample_ID", [f"{mode}-{i+1:04d}" for i in range(len(df))])
    dg.insert(0, "Sample_ID", df.Sample_ID)
    return df, dg

if __name__ == "__main__":
    for mode, name in [("EG", "MFC_Mode1_Electricity_Generation"), ("WWT", "MFC_Mode2_Wastewater_Treatment")]:
        df, dg = build(mode, N)
        df.to_csv(f"{OUT}/{name}.csv", index=False)
        dg.to_csv(f"{OUT}/{name}_bacteria_diagnostics.csv", index=False)
        print(mode, df.shape, "rejected non-viable:", rejected.get(mode, 0)); print(df.describe().T.round(2).to_string())
