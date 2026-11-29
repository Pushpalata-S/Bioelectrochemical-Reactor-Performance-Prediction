"""Figures for the synthetic-data ML project (EDA + model results). Usage: python make_figures.py <out_dir>"""
import sys, numpy as np, pandas as pd, joblib, matplotlib, warnings
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.inspection import partial_dependence
warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
BLUE, ORANGE, AQUA, YEL, MAG, GREEN, VIO, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"
INK, INK2, GRID, SURF, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a3a29c"
FAM_COL = {"Ensemble": BLUE, "Boosting": AQUA, "Linear": YEL, "Instance-based": MAG, "Kernel-based": VIO, "Probabilistic": ORANGE, "Baseline": MUTED}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10, "axes.edgecolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
seq = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
div = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#eb6834", "#f0efec", "#2a78d6"])

def save(fig, name): fig.tight_layout(); fig.savefig(f"{OUT}/figures/{name}.png", dpi=160, bbox_inches="tight"); plt.close(fig)

for mode, short in (("Mode1_Electricity", "M1"), ("Mode2_Wastewater", "M2")):
    S = joblib.load(f"{OUT}/models/_{mode}_state.joblib")
    df = pd.concat([S["train"], S["test"]], ignore_index=True); cfg = S["cfg"]; res = S["res"]; best = S["best"]; num, cat = S["num"], S["cat"]
    tgt = np.log10(df[cfg["target"]]) if cfg["log"] else df[cfg["target"]]
    title = "Mode 1 (electricity generation)" if short == "M1" else "Mode 2 (wastewater treatment)"

    # 01 target distribution by substrate
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax[0].hist(tgt, bins=30, color=BLUE, edgecolor=SURF, lw=0.8); ax[0].set_xlabel(cfg["label"]); ax[0].set_ylabel("rows")
    ax[0].set_title(f"{title}: target distribution (n={len(df)})"); ax[0].yaxis.grid(True, color=GRID); ax[0].set_axisbelow(True)
    order = df.groupby("Substrate_Type")[cfg["target"]].median().sort_values().index
    data = [(np.log10(df.loc[df.Substrate_Type == s, cfg["target"]]) if cfg["log"] else df.loc[df.Substrate_Type == s, cfg["target"]]) for s in order]
    ax[1].boxplot(data, orientation="horizontal", widths=.55, patch_artist=True, boxprops=dict(facecolor="#cde2fb", edgecolor=INK2),
                  medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2), flierprops=dict(marker=".", markersize=3, color=INK2))
    ax[1].set_yticks(range(1, len(order) + 1)); ax[1].set_yticklabels([f"{s} (n={(df.Substrate_Type == s).sum()})" for s in order])
    ax[1].set_xlabel(cfg["label"]); ax[1].set_title("Target by substrate"); ax[1].xaxis.grid(True, color=GRID); ax[1].set_axisbelow(True)
    save(fig, f"{short}_01_target_distribution")

    # 02 numeric feature distributions
    n = len(num); cols = 5; rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(14, 2.4 * rws))
    for a, c in zip(axs.flat, num):
        x = df[c]; lg = c in ("Initial_COD_mg_L", "Ammonium_N_mg_L", "Reactor_Volume_L", "Anode_Area_cm2", "External_Resistance_Ohm", "HRT_h", "Organic_Loading_Rate_kg_m3_d", "Conductivity_mS_cm")
        a.hist(np.log10(x) if lg else x, bins=25, color=BLUE, edgecolor=SURF, lw=0.6)
        a.set_title(("log10 " if lg else "") + c, fontsize=8.5); a.tick_params(labelsize=7.5); a.set_yticks([])
    for a in list(axs.flat)[n:]: a.axis("off")
    fig.suptitle(f"{title}: input feature distributions (no missing values, n={len(df)})", fontsize=10, fontweight="bold")
    save(fig, f"{short}_02_numeric_feature_distributions")

    # 03 categorical frequencies
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
    for a, c in zip(axs.flat, cat):
        vc = df[c].value_counts().sort_values()
        a.barh(vc.index, vc.values, color=BLUE, height=.65)
        for y, v in enumerate(vc.values): a.text(v + 1, y, str(v), va="center", fontsize=7.5, color=INK)
        a.set_title(c); a.tick_params(axis="y", labelsize=7.5); a.xaxis.grid(True, color=GRID); a.set_axisbelow(True)
    save(fig, f"{short}_03_category_frequencies")

    # 04 configuration x substrate
    ct = pd.crosstab(df.MFC_Configuration, df.Substrate_Type)
    fig, a = plt.subplots(figsize=(12, 3.8))
    a.imshow(ct.values, cmap=seq, aspect="auto")
    a.set_xticks(range(ct.shape[1])); a.set_xticklabels(ct.columns, rotation=30, ha="right", fontsize=8)
    a.set_yticks(range(ct.shape[0])); a.set_yticklabels(ct.index, fontsize=8)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]; a.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > ct.values.max() * .55 else INK)
    for s in a.spines.values(): s.set_visible(False)
    a.set_title(f"{title}: configuration × substrate (row counts) — every combination is covered")
    save(fig, f"{short}_04_configuration_x_substrate")

    # 05 Spearman correlation (numeric inputs + target)
    m = df[num].copy(); m["TARGET: " + cfg["target"]] = df[cfg["target"]]
    cm = m.corr("spearman")
    fig, a = plt.subplots(figsize=(10.5, 8.5))
    a.imshow(cm.values, cmap=div, vmin=-1, vmax=1)
    a.set_xticks(range(len(cm))); a.set_xticklabels(cm.columns, rotation=55, ha="right", fontsize=7.5)
    a.set_yticks(range(len(cm))); a.set_yticklabels(cm.index, fontsize=7.5)
    for i in range(len(cm)):
        for j in range(len(cm)):
            a.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color=INK)
    for s in a.spines.values(): s.set_visible(False)
    a.set_title(f"{title}: Spearman correlation (orange = negative, blue = positive)")
    save(fig, f"{short}_05_correlation_heatmap")

    # 06 model comparison R2 (test bar + CV mean ± sd)
    r = res.sort_values("Test_R2")
    fig, a = plt.subplots(figsize=(10, 5.8))
    y = np.arange(len(r))
    a.barh(y, r.Test_R2.clip(lower=-0.1), color=[FAM_COL[f] for f in r.Family], height=.6, label="bar = test R² (held-out 20%)")
    a.errorbar(r.CV_R2_mean.clip(lower=-0.1), y, xerr=r.CV_R2_sd, fmt="o", color=INK, ms=4, capsize=3, lw=1, label="5-fold CV R² (mean ± SD)")
    for yy, (t, mdl) in enumerate(zip(r.Test_R2, r.Model)):
        a.text(1.03, yy, f"{t:.3f}" + ("  best" if mdl == best else ""), va="center", fontsize=8, color=INK,
               fontweight="bold" if mdl == best else "normal")
    a.set_yticks(y); a.set_yticklabels(r.Model); a.set_xlim(-0.1, 1.22); a.text(1.03, len(r) - 0.3, "test R²", fontsize=8, color=INK2); a.axvline(0, color=INK2, lw=0.8)
    a.set_xlabel("R²"); a.xaxis.grid(True, color=GRID); a.set_axisbelow(True)
    a.set_title(f"{title}: 11 algorithms, target = {cfg['label']}")
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAM_COL.values()]
    fig.legend(hs, list(FAM_COL.keys()), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=7, frameon=False, fontsize=7.5, title="bar colour = model family", title_fontsize=7.5)
    a.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, frameon=False, fontsize=7.5)
    save(fig, f"{short}_06_model_comparison_R2")

    # 07 MAE comparison
    r = res.sort_values("Test_MAE", ascending=False)
    fig, a = plt.subplots(figsize=(9, 4.8))
    a.barh(r.Model, r.Test_MAE, color=[FAM_COL[f] for f in r.Family], height=.6)
    for yy, v in enumerate(r.Test_MAE): a.text(v * 1.01, yy, f"{v:.3f}" if cfg["log"] else f"{v:.2f}", va="center", fontsize=8)
    unit = "log10 units (0.1 ≈ ±26%)" if cfg["log"] else "percentage points"
    a.set_xlabel(f"Test MAE ({unit}) — lower is better"); a.xaxis.grid(True, color=GRID); a.set_axisbelow(True)
    a.set_title(f"{title}: mean absolute error on the test set")
    save(fig, f"{short}_07_model_comparison_MAE")

    # 08 predicted vs actual (best) + 09 residuals
    p = S["fitted"][best].predict(S["Xte"]); yte = S["yte"].values
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    lo, hi = min(yte.min(), p.min()), max(yte.max(), p.max()); pad = (hi - lo) * .05
    for s_, g in pd.DataFrame(dict(y=yte, p=p, s=S["test"].MFC_Configuration)).groupby("s"):
        ax[0].scatter(g.y, g.p, s=30, edgecolor=SURF, lw=1.2, label=s_, color=[BLUE, ORANGE, AQUA, YEL, VIO][sorted(S["test"].MFC_Configuration.unique()).index(s_)])
    ax[0].plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, ls="--", lw=1)
    ax[0].set_xlabel("actual " + cfg["label"]); ax[0].set_ylabel("predicted"); ax[0].legend(frameon=False, fontsize=7.5)
    rr = res.set_index("Model").loc[best]
    ax[0].set_title(f"Best model ({best}) on test set: R² = {rr.Test_R2:.3f}, MAE = {rr.Test_MAE:.3f}"); ax[0].grid(color=GRID)
    ax[1].scatter(p, yte - p, s=26, color=BLUE, edgecolor=SURF, lw=1); ax[1].axhline(0, color=INK2, ls="--", lw=1)
    ax[1].set_xlabel("predicted"); ax[1].set_ylabel("residual (actual − predicted)"); ax[1].grid(color=GRID)
    ax[1].set_title("Residuals: no trend = no systematic bias")
    save(fig, f"{short}_08_best_model_pred_vs_actual_residuals")

    # 10 permutation importance (best)
    imp = S["imp"].head(15).iloc[::-1]
    fig, a = plt.subplots(figsize=(9, 5.2))
    a.barh(imp.Feature, imp.Importance_mean_R2_drop, xerr=imp.Importance_sd, color=BLUE, height=.6, ecolor=INK2, capsize=2)
    a.set_xlabel("drop in test R² when the feature is shuffled (permutation importance)"); a.xaxis.grid(True, color=GRID); a.set_axisbelow(True)
    a.set_title(f"{title}: what the best model ({best}) relies on")
    save(fig, f"{short}_09_feature_importance_best_model")

    # 11 partial dependence: bacteria / operating effects learned by the model
    pdf = ["pH", "Temperature_C", "External_Resistance_Ohm" if short == "M1" else "HRT_h", "Conductivity_mS_cm"]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    for a, f in zip(axs, pdf):
        pdr = partial_dependence(S["fitted"][best], S["Xtr"], [f], grid_resolution=30, kind="average", percentiles=(0.01, 0.99))
        xs, ys_ = pdr["grid_values"][0], pdr["average"][0]
        a.plot(xs, ys_, color=BLUE, lw=2)
        if f in ("External_Resistance_Ohm", "HRT_h", "Conductivity_mS_cm"): a.set_xscale("log")
        a.set_xlabel(f); a.set_title(f"effect of {f}", fontsize=9); a.grid(color=GRID)
    axs[0].set_ylabel("predicted " + ("log10 power" if cfg["log"] else "COD removal %"))
    fig.suptitle(f"{title}: partial dependence of the best model ({best}) — the learned pH / temperature / design effects", fontsize=10, fontweight="bold")
    save(fig, f"{short}_10_partial_dependence")

# external test figure
ext = pd.read_csv(f"{OUT}/results/external_test_predictions.csv"); er = pd.read_csv(f"{OUT}/results/external_test_on_real_literature_rows.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, mode, lab in ((ax[0], "Mode1_Electricity", "log10 power density (mW/m²)"), (ax[1], "Mode2_Wastewater", "COD removal (%)")):
    e = ext[(ext.Mode == mode) & (ext.Model == "Gradient Boosting")]; s = er[(er.Mode == mode) & (er.Model == "Gradient Boosting")].iloc[0]
    a.scatter(e.Actual, e.Predicted, s=36, color=ORANGE, edgecolor=SURF, lw=1.2)
    lo, hi = min(e.Actual.min(), e.Predicted.min()), max(e.Actual.max(), e.Predicted.max())
    a.plot([lo, hi], [lo, hi], color=INK2, ls="--", lw=1)
    a.set_xlabel("actual (real literature row) " + lab); a.set_ylabel("predicted by synthetic-trained model"); a.grid(color=GRID)
    a.set_title(f"{mode.replace('_', ' ')}: n={int(s.n_real_rows)}, R² = {s.External_R2:.2f}, bias = {s.Bias_mean_pred_minus_actual:+.2f}")
fig.suptitle("External check: models trained only on synthetic data, tested on real literature rows (4 dashboard features)", fontsize=10, fontweight="bold")
save(fig, "EXT_external_test_real_literature")
print("figures done")
