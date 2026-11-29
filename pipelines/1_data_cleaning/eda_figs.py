import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = pd.read_pickle("out/_state.pkl"); ml = S["ml"]; raw = S["raw"]
BLUE, ORANGE, AQUA, YEL, MAG, GREEN, VIO, RED = "#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300","#4a3aa7","#e34948"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titleweight": "bold", "axes.titlesize": 10})
F = list(ml.columns); NUM = ["Initial_COD_mg_L","pH","Temperature_C","HRT_h","External_Resistance_Ohm","Reactor_Volume_L"]

# 1 missingness map (rows x features) + bar
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [3, 1.4]})
M = ml.notna().astype(int).values
a.imshow(M, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#f0efec", BLUE]), interpolation="nearest")
a.set_xticks(range(10)); a.set_xticklabels(F, rotation=40, ha="right")
src = raw.Source_ID.values; ticks = [i for i in range(len(src)) if i == 0 or src[i] != src[i-1]]
a.set_yticks(ticks); a.set_yticklabels([f"{raw.Row_ID[i]} ({src[i]})" for i in ticks])
for t in ticks[1:]: a.axhline(t - .5, color=INK, lw=.8)
a.set_title("Missing-value map  (blue = reported, grey = NaN; lines separate sources)")
pct = ml.notna().mean().mul(100).sort_values()
b.barh(pct.index, pct.values, color=BLUE, height=.6)
for y, v in enumerate(pct.values): b.text(v + 1, y, f"{v:.0f}%", va="center", color=INK, fontsize=8)
b.set_xlim(0, 115); b.set_title("% rows with a value"); b.xaxis.grid(True, color=GRID); b.set_axisbelow(True)
fig.tight_layout(); fig.savefig("out/figures/01_missing_values.png", dpi=160); plt.close()

# 2 numeric distributions: strip + box, log scale where spread is wide
fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, c in zip(axs.flat, NUM):
    s = ml[c].dropna(); logx = c in ("Initial_COD_mg_L", "HRT_h", "Reactor_Volume_L", "External_Resistance_Ohm")
    if len(s) >= 4:
        ax.boxplot(s, orientation="horizontal", widths=.5, patch_artist=True, boxprops=dict(facecolor="#cde2fb", edgecolor=INK2),
                   medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2), showfliers=False)
    ax.scatter(s, 1 + np.random.default_rng(1).uniform(-.12, .12, len(s)), s=22, color=BLUE, edgecolor=SURF, lw=1, zorder=3)
    ax.set_ylim(.5, 1.5)
    if logx: ax.set_xscale("log")
    ax.set_yticks([]); ax.set_title(f"{c}  (n={len(s)}/67)"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    if len(s) < 4: ax.text(.5, .2, "too few values for a distribution", transform=ax.transAxes, ha="center", color=INK2)
fig.suptitle("Numerical features after cleaning (box = IQR, dots = every observation; log axis where values span decades)", fontsize=10)
fig.tight_layout(); fig.savefig("out/figures/02_numeric_distributions.png", dpi=160); plt.close()

# 3 categorical frequencies
fig, axs = plt.subplots(2, 2, figsize=(13, 10))
for ax, c in zip(axs.flat, ["Wastewater_Type", "MFC_Configuration", "Anode_Material", "Cathode_Material"]):
    vc = ml[c].fillna("<missing>").value_counts().sort_values()
    cols = ["#c3c2b7" if k == "<missing>" else BLUE for k in vc.index]
    ax.barh(vc.index, vc.values, color=cols, height=.65)
    for y, v in enumerate(vc.values): ax.text(v + .2, y, str(v), va="center", fontsize=7.5, color=INK)
    ax.set_title(f"{c}  ({ml[c].nunique()} categories)"); ax.tick_params(axis="y", labelsize=7.5)
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("out/figures/03_category_frequencies.png", dpi=160); plt.close()

# 4 COD vs HRT (only numeric pair with useful overlap), coloured by configuration
d = ml.dropna(subset=["Initial_COD_mg_L", "HRT_h"]).copy(); d["cfg"] = d.MFC_Configuration.fillna("<missing>")
ks = [k for k in d.cfg.value_counts().index if k != "<missing>"]
pal = dict(zip(ks, [BLUE, ORANGE, AQUA, YEL, MAG, GREEN, VIO, RED])); pal["<missing>"] = "#a3a29c"
fig, ax = plt.subplots(figsize=(8, 5.2))
for k, g in d.groupby("cfg"):
    ax.scatter(g.Initial_COD_mg_L, g.HRT_h, s=48, color=pal[k], edgecolor=SURF, lw=2, label=f"{k} (n={len(g)})", zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Initial COD (mg/L, log)"); ax.set_ylabel("HRT (h, log)")
rho = d[["Initial_COD_mg_L", "HRT_h"]].corr("spearman").iloc[0, 1]
ax.set_title(f"Initial COD vs HRT — only numeric pair with ≥10 joint observations (n={len(d)}, Spearman ρ={rho:.2f})")
ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("out/figures/04_COD_vs_HRT.png", dpi=160); plt.close()

# 5 configuration x wastewater heatmap (counts)
ct = S["cross_cfg_ww"]
fig, ax = plt.subplots(figsize=(12, 4.8))
seq = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
ax.imshow(ct.values, cmap=seq, aspect="auto")
ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, rotation=40, ha="right", fontsize=7.5)
ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index, fontsize=7.5)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        v = ct.values[i, j]
        if v: ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v >= 4 else INK)
ax.set_title("MFC configuration × wastewater type (row counts) — sparse cells show limited coverage")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig("out/figures/05_config_x_wastewater.png", dpi=160); plt.close()
print("ok")
