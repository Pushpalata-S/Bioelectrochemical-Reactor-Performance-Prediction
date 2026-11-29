import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mfc_model import Reactor, cpm, ctmi, free_ammonia, f_ammonia
from calib import base
BLUE, ORANGE, AQUA, YEL = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"; INK2, GRID, SURF = "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 9.5, "axes.edgecolor": INK2})
def med(kw, key, n=12):
    p = dict(base, **kw); return float(np.median([Reactor(p, np.random.default_rng(s)).run()[key] for s in range(n)]))
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
# 1 pH -> bacteria + power
ph = np.linspace(5, 10, 26)
a = ax[0, 0]; a.plot(ph, [cpm(x, 5.0, 7.3, 10.0) for x in ph], color=BLUE, lw=2, label="exoelectrogen activity f(pH)")
a.plot(ph, [cpm(x, 4.5, 7.0, 9.8) for x in ph], color=ORANGE, lw=2, label="competing bacteria f(pH)")
pw = np.array([med(dict(pH=x), "Pmax", 6) for x in ph]); a.plot(ph, pw / pw.max(), color=AQUA, lw=2, ls="--", label="max power (relative)")
a.set_title("pH changes the bacteria, which changes power"); a.set_xlabel("bulk pH"); a.legend(frameon=False, fontsize=7.5); a.grid(color=GRID)
# 2 temperature
T = np.arange(4, 47, 2); a = ax[0, 1]
a.plot(T, [ctmi(t, -5, 35, 47) for t in T], color=BLUE, lw=2, label="exoelectrogen activity f(T)")
pw = np.array([med(dict(Temperature_C=t), "Pmax", 6) for t in T]); a.plot(T, pw / pw.max(), color=AQUA, lw=2, ls="--", label="max power, acetate (relative)")
pw2 = np.array([med(dict(Temperature_C=t, Substrate_Type="Domestic wastewater", Conductivity_mS_cm=1.2, Buffer_mM=4, BOD5_COD_Ratio=0.55, Initial_COD_mg_L=400), "Pmax", 6) for t in T])
a.plot(T, pw2 / pw2.max(), color=YEL, lw=2, ls="--", label="max power, domestic WW (relative)")
a.set_title("Temperature: optimum near 35 °C, collapse above ~45 °C"); a.set_xlabel("°C"); a.legend(frameon=False, fontsize=7.5); a.grid(color=GRID)
# 3 Rext
Rs = np.array([10, 22, 47, 100, 150, 220, 330, 470, 680, 1000, 2200, 4700]); a = ax[0, 2]
P, CE = [], []
for r in Rs:
    o = [Reactor(dict(base, External_Resistance_Ohm=float(r)), np.random.default_rng(s)).run() for s in range(8)]
    P.append(np.median([x["P_rext"] for x in o]) * 1000); CE.append(np.median([x["CE"] for x in o]))
rint = med({}, "Rint")
P, CE = np.array(P), np.array(CE)
a.semilogx(Rs, P / P.max(), color=BLUE, lw=2, marker="o", ms=4, label=f"power at Rext (max {P.max():.0f} mW/m²)")
a.semilogx(Rs, CE / 100, color=ORANGE, lw=2, marker="s", ms=4, label="Coulombic efficiency (fraction)")
a.axvline(rint, color=INK2, ls=":", lw=1); a.text(rint * 1.08, 0.05, f"Rint ≈ {rint:.0f} Ω", fontsize=7.5, color=INK2)
a.set_title("External resistance: power peaks at Rext ≈ Rint, CE falls"); a.set_xlabel("Rext (Ω, log)"); a.set_ylabel("relative value")
a.legend(loc="lower left", frameon=False, fontsize=7.5); a.grid(color=GRID)
# 4 conductivity x spacing
a = ax[1, 0]; cs = np.array([0.5, 1, 2, 4, 7, 10, 15, 20])
for d, col in ((1, ORANGE), (2, BLUE), (4, AQUA), (8, YEL)):
    a.semilogx(cs, [med(dict(Conductivity_mS_cm=c, Electrode_Spacing_cm=d), "Pmax", 4) * 1000 for c in cs], color=col, lw=2, label=f"{d} cm spacing")
a.set_title("Ohmic loss: conductivity × electrode spacing"); a.set_xlabel("conductivity (mS/cm, log)"); a.set_ylabel("max power (mW/m²)")
a.legend(frameon=False, fontsize=7.5); a.grid(color=GRID)
# 5 ammonia x pH
a = ax[1, 1]; tans = np.array([50, 250, 500, 1000, 2000, 3000, 4000])
for pH_, col in ((6.8, BLUE), (7.5, AQUA), (8.2, ORANGE)):
    a.plot(tans, [f_ammonia(free_ammonia(t, pH_, 30), 10) for t in tans], color=col, lw=2, label=f"pH {pH_}")
a.axvline(894, color=INK2, ls=":", lw=1); a.text(920, 0.9, "EC50 894 mg N/L\n(Nam 2010, ~pH 7)", fontsize=7, color=INK2)
a.set_title("Same ammonia is more toxic at higher pH (free NH₃)"); a.set_xlabel("total ammonia N (mg/L)"); a.set_ylabel("exoelectrogen activity")
a.legend(frameon=False, fontsize=7.5); a.grid(color=GRID)
# 6 HRT -> removal for 3 wastewaters
a = ax[1, 2]; H = np.array([2, 4, 8, 12, 24, 48, 72, 120, 168])
for sub, cod, bod, col in (("Domestic wastewater", 400, 0.55, BLUE), ("Brewery wastewater", 3000, 0.7, AQUA), ("Landfill leachate", 3000, 0.2, ORANGE)):
    a.semilogx(H, [med(dict(Substrate_Type=sub, Initial_COD_mg_L=cod, BOD5_COD_Ratio=bod, HRT_h=float(h), Flow_Regime="CSTR", Conductivity_mS_cm=2, Buffer_mM=10), "removal", 4) for h in H],
               color=col, lw=2, marker="o", ms=3.5, label=sub)
a.set_title("HRT and biodegradability set COD removal"); a.set_xlabel("HRT (h, log)"); a.set_ylabel("COD removal (%)"); a.legend(frameon=False, fontsize=7.5); a.grid(color=GRID)
fig.tight_layout(); fig.savefig("out/fig1_mechanisms.png", dpi=160); plt.close()

# real vs synthetic
EG = pd.read_csv("out/MFC_Mode1_Electricity_Generation.csv"); WW = pd.read_csv("out/MFC_Mode2_Wastewater_Treatment.csv")
import os
real = pd.read_csv(os.environ.get("REAL_TARGETS", "../../1_Literature_Data_Cleaning/MFC_targets_NOT_features.csv"))
rpd = pd.to_numeric(real.Power_Density_mW_per_m2_std, errors="coerce").dropna(); rcod = pd.to_numeric(real.COD_Removal_pct, errors="coerce").dropna()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
bins = np.linspace(-1, 4, 31)
ax[0].hist(np.log10(EG.Max_Power_Density_mW_m2), bins=bins, color=BLUE, alpha=.55, density=True, label=f"synthetic Mode 1 max power (n={len(EG)})")
ax[0].hist(np.log10(WW.Power_Density_mW_m2.clip(lower=0.1)), bins=bins, color=AQUA, alpha=.55, density=True, label=f"synthetic Mode 2 power (n={len(WW)})")
ax[0].plot(np.log10(rpd.clip(lower=0.1)), np.full(len(rpd), -0.03), "|", color=ORANGE, ms=14, mew=2, label=f"your 67-row literature data (n={len(rpd)})")
ax[0].set_xlabel("log10 power density (mW/m²)"); ax[0].set_title("Power density: synthetic vs real literature values"); ax[0].legend(frameon=False, fontsize=7.5)
b2 = np.linspace(0, 100, 26)
ax[1].hist(WW.COD_Removal_pct, bins=b2, color=AQUA, alpha=.55, density=True, label="synthetic Mode 2")
ax[1].hist(EG.COD_Removal_pct, bins=b2, color=BLUE, alpha=.45, density=True, label="synthetic Mode 1")
ax[1].plot(rcod, np.full(len(rcod), -0.001), "|", color=ORANGE, ms=14, mew=2, label=f"your literature data (n={len(rcod)})")
ax[1].set_xlabel("COD removal (%)"); ax[1].set_title("COD removal: synthetic vs real literature values"); ax[1].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig("out/fig2_synthetic_vs_real.png", dpi=160); plt.close()
print("real PD range", rpd.min(), rpd.median(), rpd.max(), " real COD", rcod.min(), rcod.median(), rcod.max())
print("syn EG PD", EG.Max_Power_Density_mW_m2.quantile([0,.5,1]).values, " WW PD", WW.Power_Density_mW_m2.quantile([0,.5,1]).values)
