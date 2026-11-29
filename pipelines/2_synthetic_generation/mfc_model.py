"""
Mechanistic MFC model used to generate literature-calibrated synthetic data.

Every output is computed from physics/biology, not drawn at random:
  bacteria  : cardinal pH model (Rosso 1995), cardinal temperature model (CTMI),
              Monod substrate kinetics, free-ammonia inhibition (Nam et al. 2010)
  anode     : local biofilm acidification under current (Franks et al. 2009)
  electrical: polarization curve  V(j) = OCV - activation - ohmic - concentration losses
              ohmic = electrode spacing / conductivity (+ separator), conductivity +2 %/°C
  mass bal. : COD removed = electrogenic (from current, Faraday) + non-electrogenic
              (methanogens/fermenters/aerobes); non-biodegradable fraction never removed
  efficiency: CE = electrogenic COD / total COD removed
"""
import numpy as np
from scipy.optimize import brentq

F, R = 96485.0, 8.314

# ---------------------------------------------------------------- bacteria response functions
def cpm(x, xmin, xopt, xmax):
    """Cardinal (pH or T) model, Rosso et al. 1995 form. 0 outside (xmin, xmax), 1 at xopt."""
    if x <= xmin or x >= xmax: return 0.0
    num = (x - xmin) * (x - xmax)
    den = num - (x - xopt) ** 2
    return float(np.clip(num / den, 0, 1))

def ctmi(T, Tmin, Topt, Tmax):
    """Cardinal temperature model with inflection (Rosso 1993)."""
    if T <= Tmin or T >= Tmax: return 0.0
    num = (T - Tmax) * (T - Tmin) ** 2
    den = (Topt - Tmin) * ((Topt - Tmin) * (T - Topt) - (Topt - Tmax) * (Topt + Tmin - 2 * T))
    return float(np.clip(num / den, 0, 1))

def free_ammonia(tan_mgN, pH, T):
    """Free NH3-N (mg N/L) from total ammonia N: Anthonisen et al. 1976 equilibrium."""
    pKa = 0.09018 + 2729.92 / (T + 273.15)
    return tan_mgN / (1 + 10 ** (pKa - pH))

def f_ammonia(fa, ec50):
    return 1.0 / (1.0 + (fa / ec50) ** 1.3)

# ---------------------------------------------------------------- material / design tables
ANODE = {  # max biofilm current density at optimum, A/m2 (projected); specific-area driven
    "Carbon brush": 15.0, "Graphite felt": 12.0, "Carbon felt": 11.0, "Carbon cloth": 8.5,
    "Carbon paper": 6.0, "Graphite plate": 4.0, "Granular graphite": 7.0, "Stainless steel mesh": 3.5}
CATHODE = {  # (OCV offset V vs Pt, exchange current A/m2, mass-transfer limit A/m2 for aqueous cathodes)
    "Carbon cloth with Pt catalyst": (0.00, 0.35, None),
    "Activated carbon air cathode": (-0.02, 0.33, None),
    "Carbon cloth with MnO2 catalyst": (-0.05, 0.18, None),
    "Plain carbon cloth (no catalyst)": (-0.14, 0.035, None),
    "Biocathode (carbon felt)": (-0.06, 0.12, None),
    "Graphite plate (aqueous O2)": (-0.10, 0.06, 1.2),
    "Carbon felt (wetland surface)": (-0.12, 0.05, 0.9)}
SEPARATOR_R = {"No separator": 0.0, "J-cloth": 0.002, "CEM": 0.012, "Nafion 117": 0.010, "AEM": 0.008}  # Ohm m2

SUBSTRATE = {  # electro-active share, Ks (mg COD/L), non-electrogenic Ks
    "Acetate (synthetic)":        dict(fe=1.00, Ks=141, Ks_ne=200, ne=1.0),   # Ks: Liu, Cheng & Logan 2005
    "Glucose (synthetic)":        dict(fe=0.75, Ks=250, Ks_ne=150, ne=2.5),
    "Synthetic wastewater":       dict(fe=0.60, Ks=300, Ks_ne=200, ne=2.5),
    "Domestic wastewater":        dict(fe=0.35, Ks=350, Ks_ne=250, ne=6.0),
    "Brewery wastewater":         dict(fe=0.50, Ks=450, Ks_ne=300, ne=4.0),
    "Food processing wastewater": dict(fe=0.50, Ks=500, Ks_ne=300, ne=4.0),
    "Dairy wastewater":           dict(fe=0.45, Ks=550, Ks_ne=350, ne=4.0),
    "Swine wastewater":           dict(fe=0.35, Ks=800, Ks_ne=500, ne=4.0),
    "Landfill leachate":          dict(fe=0.25, Ks=900, Ks_ne=600, ne=2.0)}

def sigma_T(sigma25_mS, T):  # conductivity at T, S/m
    return sigma25_mS * 0.1 * (1 + 0.02 * (T - 25))

# ---------------------------------------------------------------- one reactor
class Reactor:
    def __init__(self, p, rng):
        self.p = p
        T, pH = p["Temperature_C"], p["pH"]
        sub = SUBSTRATE[p["Substrate_Type"]]
        self.sub = sub
        # biological variability between reactors / inocula (lognormal)
        self.bio_var = rng.lognormal(0, 0.15)
        self.ne_var = rng.lognormal(0, 0.20)
        self.r_var = rng.lognormal(0, 0.08)
        # bacteria state
        self.fT_an = ctmi(T, -5.0, 35.0, 47.0)          # exoelectrogens (mesophilic)
        self.fT_ne = ctmi(T, -8.0, 35.0, 45.0)          # fermenters / methanogens / aerobes
        self.fa = free_ammonia(p.get("Ammonium_N_mg_L", 30.0), pH, T)
        acc = 3.0 if p["Substrate_Type"] in ("Swine wastewater", "Landfill leachate") else 1.0  # acclimated inocula (assumption)
        self.fNH3_an = f_ammonia(self.fa, 10.0 * acc)   # EC50 free NH3 = 10 mg N/L (Nam et al. 2010)
        self.fNH3_ne = f_ammonia(self.fa, 25.0 * acc)
        self.buffer_mM = p["Buffer_mM"]
        # oxygen intrusion near an air cathode (Cheng, Liu & Logan 2006: 1 cm spacing lost power & CE)
        aircat = p["MFC_Configuration"] in ("Single-chamber air-cathode", "Stacked air-cathode", "Tubular")
        d = p["Electrode_Spacing_cm"]
        self.fO2 = 1 - 0.75 * np.exp(-(d - 0.5) / 0.6) if aircat else 1.0
        self.aerobic = (1.2 * np.exp(-d / 1.0) + 0.1) if aircat else 0.05   # O2-driven COD loss factor
        # electrical constants
        self.A = p["Anode_Area_cm2"] * 1e-4                    # m2
        self.V_L = p["Reactor_Volume_L"]
        self.r_ohm = ((d / 100) / sigma_T(p["Conductivity_mS_cm"], T) + SEPARATOR_R[p["Separator"]]) * self.r_var
        off, j0c, jLc = CATHODE[p["Cathode_Material"]]
        self.j0c = j0c * np.exp(-20000 / R * (1 / (T + 273.15) - 1 / 303.15)) * np.exp(0.25 * (pH - 7))  # Ea ~20 kJ/mol; ORR helped by higher pH (He et al. 2008)
        if p["MFC_Configuration"] == "Dual-chamber" and jLc is None:
            jLc = 1.5   # aqueous cathode: dissolved-O2 mass-transfer limit
        self.jLc = None if jLc is None else jLc * (1 + 0.02 * (T - 25))
        self.OCV0 = 0.80 + off
        self.jmax_an = ANODE[p["Anode_Material"]] * sub["fe"] * self.fT_an * self.fNH3_an * self.fO2 * self.bio_var
        self.stack = 0.85 if p["MFC_Configuration"] == "Stacked air-cathode" else 1.0
        self.membrane = p["Separator"] in ("CEM", "Nafion 117", "AEM")
        self.Rext = p["External_Resistance_Ohm"]

    # anode limiting current at substrate S, with local biofilm pH under current j_guess
    def j_lim(self, S, j_guess=0.5):
        dpH = 0.9 * (j_guess / (j_guess + 1.5)) / (1 + self.buffer_mM / 20)
        self.pH_local = self.p["pH"] - dpH
        self.fpH_an = cpm(self.pH_local, 5.0, 7.3, 10.0)
        Sb = max(S, 0.0)
        return max(self.jmax_an * self.fpH_an * Sb / (self.sub["Ks"] + Sb), 1e-6)

    def ocv(self, jl):
        act = jl / (jl + 0.5)                         # weak/young biofilm -> anode sits less negative
        return (self.OCV0 - 0.10 * (1 - act)) * (1 - 0.25 * (1 - self.fO2))

    def voltage(self, j, jl, ocv):
        bT = R * (self.p["Temperature_C"] + 273.15) / F
        v = ocv - 2.0 * bT * np.log1p(j / (0.08 * jl + 1e-9))      # anode activation (scales with biofilm)
        v -= 2.5 * bT * np.log1p(j / self.j0c)                      # cathode ORR activation
        v -= j * self.r_ohm                                         # ohmic
        v -= bT * np.log(jl / max(jl - j, 1e-12))                   # anode substrate/kinetic limit
        if self.jLc: v -= bT * np.log(self.jLc / max(self.jLc - j, 1e-12))
        if self.membrane:                                           # pH splitting across membrane
            v -= 0.059 * 2.0 * (j / (j + 1.0)) / (1 + self.buffer_mM / 15)
        return v * self.stack

    def operate(self, S):
        """Current density (A/m2) & voltage at the external resistor for substrate S."""
        j = 0.5
        for _ in range(2):  # couple local pH to current
            jl = self.j_lim(S, j)
            ocv = self.ocv(jl)
            cap = min(jl, self.jLc or 1e9) * (1 - 1e-6)
            g = lambda x: self.voltage(x, jl, ocv) - x * self.A * self.Rext
            j = brentq(g, 1e-12, cap) if g(cap) < 0 else cap
        return j, self.voltage(j, jl, ocv), ocv, jl

    def polarization(self, S):
        jl = self.j_lim(S, 0.5); ocv = self.ocv(jl)
        cap = min(jl, self.jLc or 1e9)
        js = np.linspace(cap * 1e-4, cap * 0.999, 600)
        V = np.array([self.voltage(x, jl, ocv) for x in js])
        P = js * V; k = int(np.argmax(P))
        Rint = (ocv - V[k]) / (js[k] * self.A)
        return dict(Pmax=P[k], j_pmax=js[k], V_pmax=V[k], OCV=ocv, Rint=Rint)

    # -------------------- COD mass balance
    def rates(self, S):
        j, V, ocv, jl = self.operate(S)
        I = j * self.A                                              # A
        r_e = I * 3600 / F * 8000 / self.V_L                        # mg COD/L/h (Faraday, 8 g COD/mol e-)
        Sb = max(S, 0)
        fpH_ne = cpm(self.p["pH"], 4.5, 7.0, 9.8)
        q_ne = self.p["q_ne"] * self.sub["ne"] * float(np.clip((self.p["Initial_COD_mg_L"] / 500) ** 0.5, 0.7, 4.0)) * self.ne_var * self.fT_ne * fpH_ne * self.fNH3_ne * (1 + self.aerobic)
        r_ne = q_ne * Sb / (self.sub["Ks_ne"] + Sb)
        return r_e, r_ne, j, V

    def run(self):
        p = self.p
        S0 = p["Initial_COD_mg_L"]; bio = min(0.98, p["BOD5_COD_Ratio"] / 0.68)
        S_nb = (1 - bio) * S0; Sb0 = S0 - S_nb; t = p["HRT_h"]
        if p["Flow_Regime"] == "CSTR":
            fun = lambda Sb: (Sb0 - Sb) - t * sum(self.rates(Sb)[:2])
            Sb = brentq(fun, 1e-9, Sb0) if fun(Sb0) < 0 else Sb0
            re, rne, j, V = self.rates(Sb)
            De, Dt = re * t, Sb0 - Sb
            j_avg, V_avg, S_pol = j, V, Sb
        else:  # batch cycle or plug flow: integrate
            n = 120; dt = t / n; Sb = Sb0; De = 0; js, Vs = [], []
            for _ in range(n):
                re, rne, j, V = self.rates(Sb)
                tot = re + rne
                use = min(tot * dt, Sb)
                if tot > 0: De += use * re / tot
                Sb -= use; js.append(j); Vs.append(V)
            Dt = Sb0 - Sb; j_avg, V_avg = float(np.mean(js)), float(np.mean(Vs))
            S_pol = 0.8 * Sb0 if p["Flow_Regime"] == "Batch" else (Sb0 - Sb) / max(np.log(Sb0 / max(Sb, 1e-6)), 1e-9)
        pol = self.polarization(max(S_pol, 1.0))
        j_pk, V_pk, _, _ = self.operate(max(S_pol, 1.0))   # steady power at the chosen resistor
        Seff = S_nb + Sb
        CE = 100 * De / Dt if Dt > 0 else 0.0
        P_op = j_avg * V_avg  # W/m2
        return dict(S_eff=Seff, removal=100 * (S0 - Seff) / S0, CE=min(CE, 99.0), j_op=j_avg, V_op=V_avg,
                    P_op=P_op, P_rext=j_pk * V_pk, j_rext=j_pk, V_rext=V_pk, **pol, Dt=Dt, A=self.A, V_L=self.V_L,
                    diag=dict(f_pH_anode=self.fpH_an, Anode_Local_pH=self.pH_local, f_T_anode=self.fT_an,
                              Free_Ammonia_mgN_L=self.fa, f_NH3_anode=self.fNH3_an, f_O2_intrusion=self.fO2,
                              Biofilm_Activity_Index=self.fpH_an * self.fT_an * self.fNH3_an * self.fO2,
                              Anode_Limiting_Current_A_m2=self.j_lim(max(S_pol, 1.0)),
                              Ohmic_ASR_Ohm_m2=self.r_ohm, Biological_variability=self.bio_var))
