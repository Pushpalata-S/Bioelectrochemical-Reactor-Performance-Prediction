import pandas as pd, numpy as np
from openpyxl.styles import Font, PatternFill, Alignment
EG = pd.read_csv("out/MFC_Mode1_Electricity_Generation.csv"); WW = pd.read_csv("out/MFC_Mode2_Wastewater_Treatment.csv")
V = pd.read_pickle("out/_validation.pkl")
F, T = "Input feature", "Target (output)"
DD = [
 ("Sample_ID", "both", "-", "ID", "Row identifier. Not a feature.", "-"),
 ("Substrate_Type", "both", "category", F, "Wastewater / substrate. Sets COD range, pH, conductivity, ammonia, biodegradability and the share of COD that exoelectrogens can use", "Pant et al. 2010 review; ranges in sheet 3"),
 ("MFC_Configuration", "both", "category", F, "Single-chamber air-cathode, Dual-chamber, Tubular, Stacked air-cathode, Constructed wetland-MFC (Mode 2 only). Sets materials, spacing, volume, separator, O2 exposure", "-"),
 ("Operation_Mode", "both", "category", F, "Batch (fed-batch cycle) or Continuous. Continuous single/dual/stacked = CSTR; tubular & wetland = plug flow", "-"),
 ("Initial_COD_mg_L", "both", "mg/L", F, "Influent / initial COD", "-"),
 ("Buffer_mM", "both", "mM", F, "Phosphate buffer (synthetic media) or alkalinity equivalent (real wastewater, mg CaCO3/L ÷ 50). Controls how far the biofilm acidifies under current", "Franks et al. 2009"),
 ("Conductivity_mS_cm", "both", "mS/cm at 25 °C", F, "Solution conductivity. Ohmic loss = spacing / conductivity; corrected +2 %/°C", "Liu, Cheng & Logan 2005; Rossi et al. 2021"),
 ("pH", "both", "-", F, "Bulk influent pH. Drives exoelectrogen and competitor activity (cardinal pH model), free-ammonia fraction and cathode ORR", "He et al. 2008; Franks et al. 2009; Rosso et al. 1995"),
 ("Ammonium_N_mg_L", "both", "mg N/L", F, "Total ammonia nitrogen. Toxic part is free NH3, which rises with pH and temperature", "Nam, Kim & Shin 2010; Anthonisen et al. 1976"),
 ("BOD5_COD_Ratio", "both", "-", F, "Biodegradability. Non-biodegradable COD = (1 - min(0.98, ratio/0.68)) x COD is never removed", "-"),
 ("Temperature_C", "both", "°C", F, "Operating temperature. Cardinal temperature model: optimum 35 °C, zero growth near 47 °C", "Larrosa-Guerrero et al. 2010; Liu, Cheng & Logan 2005"),
 ("Anode_Material", "both", "category", F, "Sets maximum biofilm current density (brush > felt > cloth > paper > plate > steel mesh)", "-"),
 ("Cathode_Material", "both", "category", F, "Catalyst sets OCV and ORR activation loss (Pt ≈ activated carbon > MnO2 > biocathode > plain carbon)", "Zhang et al. 2014; Deng et al. 2010"),
 ("Separator", "both", "category", F, "None / J-cloth / CEM / Nafion 117 / AEM. Adds ohmic resistance; ion-exchange membranes cause pH splitting loss", "-"),
 ("Electrode_Spacing_cm", "both", "cm", F, "Anode-cathode distance. Larger = more ohmic loss; below ~1.5 cm in air-cathode cells O2 leaks to the anode", "Liu, Cheng & Logan 2005; Cheng, Liu & Logan 2006"),
 ("Reactor_Volume_L", "both", "L", F, "Anode (working) liquid volume", "-"),
 ("Anode_Area_cm2", "both", "cm²", F, "Projected anode area (power densities are per this area)", "-"),
 ("External_Resistance_Ohm", "both", "Ω", F, "Load resistor. Picked near the expected internal resistance or a fixed lab value (1000 Ω)", "Jung & Regan 2011; Aelterman et al. 2008"),
 ("HRT_h", "both", "h", F, "Hydraulic retention time (continuous) or cycle time (batch)", "-"),
 ("Organic_Loading_Rate_kg_m3_d", "Mode 2", "kg COD/m³·d", F + " (derived)", "= COD x 24 / HRT / 1000. Calculated only from inputs, so no leakage. Drop it if you keep COD and HRT and want no redundancy", "-"),
 ("OCV_mV", "Mode 1", "mV", T, "Open-circuit voltage", "Liu et al. 2005 (795-798 mV)"),
 ("Internal_Resistance_Ohm", "Mode 1", "Ω", T, "From the polarization curve: (OCV - V at max power) / I at max power", "-"),
 ("Max_Power_Density_mW_m2", "Mode 1", "mW/m²", T, "Peak of the polarization (power) curve, per anode area. MAIN Mode 1 target", "-"),
 ("Max_Volumetric_Power_W_m3", "Mode 1", "W/m³", T, "Max power per reactor volume", "-"),
 ("Power_Density_at_Rext_mW_m2", "Mode 1", "mW/m²", T, "Power at the chosen resistor = Cell_Voltage x Current_Density", "-"),
 ("Cell_Voltage_mV", "both", "mV", T, "Voltage across the resistor", "-"),
 ("Current_Density_A_m2", "Mode 1", "A/m²", T, "Current per anode area at the resistor", "-"),
 ("Coulombic_Efficiency_pct", "both", "%", T, "Electrons recovered as current / electrons in COD removed", "-"),
 ("COD_Removal_pct", "both", "%", T, "MAIN Mode 2 target (secondary in Mode 1)", "-"),
 ("Effluent_COD_mg_L", "Mode 2", "mg/L", T, "Outlet COD", "-"),
 ("COD_Removal_Rate_kg_m3_d", "Mode 2", "kg/m³·d", T, "COD removed per reactor volume per day", "-"),
 ("Power_Density_mW_m2", "Mode 2", "mW/m²", T, "Average power during treatment at the chosen resistor", "-"),
 ("Normalized_Energy_Recovery_kWh_kgCOD", "Mode 2", "kWh/kg COD", T, "Electrical energy per kg COD removed", "-"),
]
dd = pd.DataFrame(DD, columns=["Column", "Dataset", "Unit", "Role", "Meaning / how it acts in the model", "Literature basis"])
EQ = pd.DataFrame([
 ("Exoelectrogen pH response", "f_pH = CPM(pH_local; 5.0, 7.3, 10.0)", "Cardinal pH model (Rosso 1995). Optimum and limits are model assumptions consistent with He et al. 2008 (best current pH 8-10 in air-cathode, anode best near neutral) and Franks et al. 2009 (growth 0.21 h⁻¹ at pH 7 vs 0.04 h⁻¹ at pH 6)"),
 ("Biofilm acidification", "pH_local = pH - 0.9·j/(j+1.5) / (1 + Buffer_mM/20)", "Franks et al. 2009 measured 6.1 at the anode vs ~7 bulk at 3.5 A/m²; buffer reduces the drop"),
 ("Competitor bacteria pH", "CPM(pH; 4.5, 7.0, 9.8)", "Fermenters / methanogens / aerobes (assumed)"),
 ("Temperature", "f_T = CTMI(T; -5, 35, 47) exoelectrogens; CTMI(T; -8, 35, 45) others", "Larrosa-Guerrero 2010 (Q10 1.6, 4-35 °C); upper limit assumed for mesophiles"),
 ("Free ammonia", "FA = TAN / (1 + 10^(pKa - pH)), pKa = 0.09018 + 2729.92/(T+273.15)", "Anthonisen et al. 1976"),
 ("Ammonia inhibition", "f_NH3 = 1 / (1 + (FA/EC50)^1.3), EC50 = 10 mg N/L (x3 for acclimated swine/leachate inocula)", "Nam, Kim & Shin 2010 (EC50 10 mg N/L free NH3; 894 mg N/L TAN)"),
 ("O2 intrusion", "f_O2 = 1 - 0.75·exp(-(d-0.5)/0.6) for air cathodes", "Cheng, Liu & Logan 2006 (1 cm spacing lowered power and CE in batch)"),
 ("Anode limiting current", "j_lim = j_max(anode) · substrate share · f_pH · f_T · f_NH3 · f_O2 · S/(Ks+S)", "Monod; Ks acetate 141 mg/L (Liu, Cheng & Logan 2005); other Ks assumed"),
 ("Polarization curve", "V = OCV - anode activation - cathode activation - j·r_ohm - concentration loss (- pH-splitting loss for membranes)", "Standard MFC loss breakdown (Logan et al. 2006)"),
 ("Ohmic resistance", "r_ohm = spacing / σ(T) + r_separator;  σ(T) = σ25(1 + 0.02(T-25))", "Liu, Cheng & Logan 2005 (spacing & ionic strength)"),
 ("Cathode", "OCV offset & exchange current by catalyst; Arrhenius 20 kJ/mol; mild pH benefit; dissolved-O2 limit for aqueous cathodes", "Zhang 2014; Deng 2010; He 2008"),
 ("Current at resistor", "solve V(j) = j·A·Rext", "Ohm's law"),
 ("COD electrogenic", "r_e = I·3600/F · 8000 / V  (mg COD/L/h)", "Faraday: 8 g COD per mol e⁻"),
 ("COD non-electrogenic", "r_ne = q_ne · f_T · f_pH · f_NH3 · (1+aerobic O2 term) · S/(Ks_ne+S)", "Methanogens, fermenters, aerobic loss near air cathodes"),
 ("Mass balance", "CSTR: S0 - S = HRT·(r_e + r_ne);  batch / plug flow: integrated over HRT", "-"),
 ("Coulombic efficiency", "CE = COD removed electrogenically / total COD removed", "Logan et al. 2006"),
 ("Noise", "Reactor-to-reactor biology: lognormal 15-20 %; measurements 2-6 %", "Typical replicate spread"),
 ("Rejected samples", "Runs with biofilm activity < 0.05 (dead reactor) are discarded, as such runs are not published", "-"),
], columns=["Relationship", "Equation", "Basis"])
ranges = pd.DataFrame([dict(Substrate=k, COD_mg_L=f"{v['cod'][0]}-{v['cod'][1]}", pH=f"{v['ph'][0]}-{v['ph'][1]}",
    Conductivity_mS_cm="0.6 + 0.125·buffer + 0.105·NaCl" if v["cond"] is None else f"{v['cond'][0]}-{v['cond'][1]}",
    NH4_N_mg_L=f"{v['nh4'][0]}-{v['nh4'][1]}", BOD5_COD=f"{v['bod'][0]}-{v['bod'][1]}") for k, v in __import__("generate").WW.items()])
lit = pd.DataFrame([
 ("Liu, Cheng & Logan 2005", "Environ. Sci. Technol. 39, 5488-5493", "https://doi.org/10.1021/es050316c", "Ionic strength, temperature, spacing"),
 ("Liu, Cheng & Logan 2005", "Environ. Sci. Technol. 39, 658-662", "https://doi.org/10.1021/es048927c", "Acetate Ks 141 mg/L, OCV 798 mV"),
 ("Cheng, Liu & Logan 2006", "Environ. Sci. Technol. 40, 2426-2432", "https://doi.org/10.1021/es051652w", "1 cm spacing, O2 crossover, CE"),
 ("Liu, Ramnarayanan & Logan 2004", "Environ. Sci. Technol. 38, 2281-2285", "https://doi.org/10.1021/es034923g", "Domestic wastewater MFC"),
 ("Ahn & Logan 2010", "Bioresour. Technol. 101, 469-475", "https://doi.org/10.1016/j.biortech.2009.07.039", "Domestic wastewater, temperature"),
 ("Larrosa-Guerrero et al. 2010", "Fuel 89, 3985-3994", "https://doi.org/10.1016/j.fuel.2010.06.025", "Temperature 4-35 °C, Q10 1.6"),
 ("He et al. 2008", "Bioelectrochemistry 74, 78-82", "https://www.gamry.com/resources-2/literature-database/publication/962", "Electrolyte pH effect"),
 ("Franks et al. 2009", "Energy Environ. Sci. 2, 113-119", "https://pubs.rsc.org/en/content/articlehtml/2009/ee/b816445b", "Biofilm pH gradient, growth vs pH"),
 ("Nam, Kim & Shin 2010", "J. Power Sources 195, 6428-6433", "https://doi.org/10.1016/j.jpowsour.2010.03.091", "Ammonia inhibition EC50"),
 ("Jung & Regan 2011", "Appl. Environ. Microbiol. 77, 564-571", "https://doi.org/10.1128/AEM.01392-10", "External resistance vs CE / methanogenesis"),
 ("Aelterman et al. 2008", "Bioresour. Technol. 99, 8895-8902", "https://www.pubmed.gov/18524577/", "Rext and current"),
 ("Zhang et al. 2014", "Environ. Sci. Technol. 48, 2075-2081", "https://doi.org/10.1021/es405029y", "Activated carbon vs Pt cathode"),
 ("Deng et al. 2010", "J. Power Sources 195, 1171-1175", "https://doi.org/10.1016/j.jpowsour.2009.08.092", "Cathode materials"),
 ("Rossi et al. 2021", "ACS Sustain. Chem. Eng. 9, 2946-2954", "https://doi.org/10.1021/acssuschemeng.0c09144", "Conductivity of wastewater & buffer"),
 ("Paucar & Sato 2022", "Energies 15, 6841", "https://doi.org/10.3390/en15186841", "Constructed wetland-MFC ranges"),
 ("Pant et al. 2010", "Bioresour. Technol. 101, 1533-1543", "https://doi.org/10.1016/j.biortech.2009.10.017", "Substrates used in MFCs"),
 ("Anthonisen et al. 1976", "J. Water Pollut. Control Fed. 48, 835-852", "-", "Free ammonia equilibrium"),
 ("Rosso et al. 1993; 1995", "J. Theor. Biol. 162; Appl. Environ. Microbiol. 61", "-", "Cardinal temperature / pH models"),
], columns=["Reference", "Journal", "Link", "Used for"])
def summ(d): 
    s = d.describe().T.round(3); s.insert(0, "missing", d.isna().sum()[s.index]); return s.reset_index().rename(columns={"index": "Column"})
cats = pd.concat([d[c].value_counts().rename_axis("Category").reset_index(name="Count").assign(Dataset=m, Column=c)
                  for m, d in (("Mode 1", EG), ("Mode 2", WW)) for c in ("Substrate_Type", "MFC_Configuration", "Operation_Mode", "Anode_Material", "Cathode_Material", "Separator")])[["Dataset", "Column", "Category", "Count"]]
with pd.ExcelWriter("out/MFC_synthetic_documentation.xlsx", engine="openpyxl") as w:
    for n, d in [("1_Data_Dictionary", dd), ("2_Model_Equations", EQ), ("3_Wastewater_Ranges", ranges), ("4_Literature_Anchors", V["anch"]),
                 ("5_Physics_Checks", V["chk"]), ("6_Trend_Checks", V["dirs"]), ("7_Learnability_RF", V["learn"]),
                 ("8_Mode1_Summary", summ(EG)), ("9_Mode2_Summary", summ(WW)), ("10_Category_Counts", cats), ("11_References", lit)]:
        d.to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]
        for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2A78D6")
        for col in ws.columns:
            L = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, L + 2), 80)
            for c in col[1:]: c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
print("ok")
