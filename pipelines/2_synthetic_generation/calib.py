import numpy as np
from mfc_model import Reactor
base = dict(Substrate_Type="Acetate (synthetic)", Initial_COD_mg_L=1000, pH=7.0, Temperature_C=30, HRT_h=48,
            External_Resistance_Ohm=1000, MFC_Configuration="Single-chamber air-cathode", Anode_Material="Carbon cloth",
            Cathode_Material="Carbon cloth with Pt catalyst", Reactor_Volume_L=0.028, Anode_Area_cm2=7,
            Electrode_Spacing_cm=4, Conductivity_mS_cm=7.0, Buffer_mM=50, Separator="No separator", Ammonium_N_mg_L=20,
            BOD5_COD_Ratio=0.70, Flow_Regime="Batch", q_ne=8.0)
if __name__ != "__main__":
    pass
def run(label, **kw):
    p = dict(base, **kw); out=[]
    for s in range(30):
        r = Reactor(p, np.random.default_rng(s)).run(); out.append(r)
    m = lambda k: np.median([o[k] for o in out])
    print(f"{label:55s} Pmax={m('Pmax')*1000:7.1f} mW/m2  OCV={m('OCV')*1000:5.0f}  Rint={m('Rint'):7.1f}  CE={m('CE'):5.1f}  rem={m('removal'):5.1f}  Pop={m('P_op')*1000:6.1f}")
if __name__ == "__main__":
    run("Liu2005 acetate SC 4cm Pt (720 @100mM; ~1000 typical)")
    run("  same 2cm (1210)", Electrode_Spacing_cm=2)
    run("  same 4cm cond 14 (~1330 @400mM)", Conductivity_mS_cm=14)
    run("  same 20C (-9%)", Temperature_C=20)
    run("  same 1cm (drop, CE drop)", Electrode_Spacing_cm=1)
    run("Domestic SC 2cm cond 1.2 (26-464, CE<30)", Substrate_Type="Domestic wastewater", Initial_COD_mg_L=300, Conductivity_mS_cm=1.2, Buffer_mM=4, Electrode_Spacing_cm=2, BOD5_COD_Ratio=0.5, HRT_h=12, Flow_Regime="CSTR", Anode_Material="Carbon brush")
    run("Domestic 4C Larrosa-ish (low)", Substrate_Type="Domestic wastewater", Initial_COD_mg_L=1200, Conductivity_mS_cm=1.5, Buffer_mM=5, Temperature_C=4, Cathode_Material="Plain carbon cloth (no catalyst)", HRT_h=72, BOD5_COD_Ratio=0.65)
    run("Domestic 35C Larrosa-ish (93 mW/m2, 94%)", Substrate_Type="Domestic wastewater", Initial_COD_mg_L=1200, Conductivity_mS_cm=1.5, Buffer_mM=5, Temperature_C=35, Cathode_Material="Plain carbon cloth (no catalyst)", HRT_h=72, BOD5_COD_Ratio=0.65)
    run("pH 6", pH=6.0); run("pH 8.5", pH=8.5); run("pH 5.5", pH=5.5); run("pH 9.5", pH=9.5)
    run("Dual chamber Nafion graphite plate aqueous (50-300)", MFC_Configuration="Dual-chamber", Separator="Nafion 117", Cathode_Material="Graphite plate (aqueous O2)", Anode_Material="Graphite plate", Electrode_Spacing_cm=10, Reactor_Volume_L=0.3, Anode_Area_cm2=40)
    run("CW-MFC (3-32 mW/m2, CE<10, rem 61-99)", Substrate_Type="Synthetic wastewater", Initial_COD_mg_L=300, MFC_Configuration="Constructed wetland-MFC", Cathode_Material="Carbon felt (wetland surface)", Anode_Material="Granular graphite", Electrode_Spacing_cm=25, Conductivity_mS_cm=1.0, Buffer_mM=4, Reactor_Volume_L=30, Anode_Area_cm2=300, HRT_h=48, Flow_Regime="PFR", Temperature_C=22, BOD5_COD_Ratio=0.55, q_ne=6)
    run("Swine TAN 2000 pH8 (ammonia inhibition)", Substrate_Type="Swine wastewater", Initial_COD_mg_L=5000, Ammonium_N_mg_L=2000, pH=8.0, Conductivity_mS_cm=12, Buffer_mM=40, BOD5_COD_Ratio=0.4)
    run("Swine TAN 2000 pH7", Substrate_Type="Swine wastewater", Initial_COD_mg_L=5000, Ammonium_N_mg_L=2000, pH=7.0, Conductivity_mS_cm=12, Buffer_mM=40, BOD5_COD_Ratio=0.4)
    for R in [10,50,100,200,500,1000,5000]: run(f"Rext {R}", External_Resistance_Ohm=R)
