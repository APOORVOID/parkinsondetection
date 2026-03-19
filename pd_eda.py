import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import warnings
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor":   "#FAFAFA",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
})

PALETTE = {0: "#1A73E8", 1: "#EA4335"} 
COLORS  = ["#1A73E8", "#EA4335"]



print("=" * 65)
print("  STEP 1 : DATA LOADING")
print("=" * 65)

df = pd.read_csv("parkinsons.data")


df.drop(columns=["name"], inplace=True)

print(f"\n  Rows    : {df.shape[0]}")
print(f"  Columns : {df.shape[1]}  (22 features + 1 target)")
print(f"\n  Columns :\n  {list(df.columns)}")
print(f"\n  First 3 rows:\n{df.head(3).to_string()}")


# — BASIC DATA INSPECTION
print("\n" + "=" * 65)
print("  STEP 2 : BASIC DATA INSPECTION")
print("=" * 65)

print("\n── Data Types ──")
print(df.dtypes.to_string())

print("\n── Missing Values ──")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "  No missing values found.")

print("\n── Descriptive Statistics ──")
print(df.describe().round(4).to_string())

print("\n── Class Distribution ──")
counts = df["status"].value_counts()
pct    = df["status"].value_counts(normalize=True) * 100
print(f"  Healthy (0) : {counts[0]:>4}  ({pct[0]:.1f}%)")
print(f"  PD      (1) : {counts[1]:>4}  ({pct[1]:.1f}%)")
print(f"  Imbalance ratio  : 1 : {counts[1]/counts[0]:.1f}")



# STEP 3 — MISSING VALUE HANDLING

print("\n" + "=" * 65)
print("  STEP 3 : MISSING VALUE HANDLING")
print("=" * 65)

features = df.drop(columns=["status"])
target   = df["status"]

num_cols = features.select_dtypes(include=np.number).columns.tolist()
cat_cols = features.select_dtypes(exclude=np.number).columns.tolist()

num_imputer = SimpleImputer(strategy="median")
features[num_cols] = num_imputer.fit_transform(features[num_cols])


if cat_cols:
    cat_imputer = SimpleImputer(strategy="most_frequent")
    features[cat_cols] = cat_imputer.fit_transform(features[cat_cols])

df_clean = features.copy()
df_clean["status"] = target.values

print("  Median imputation applied to numerical columns.")
print(f"  Missing values remaining : {df_clean.isnull().sum().sum()}")


# STEP 4 — FEATURE STANDARDIZATION

print("\n" + "=" * 65)
print("  STEP 4 : FEATURE STANDARDIZATION")
print("=" * 65)

scaler = StandardScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(df_clean[num_cols]),
    columns=num_cols
)
X_scaled["status"] = df_clean["status"].values

print("  StandardScaler applied  →  mean ≈ 0, std ≈ 1 per feature")
print(f"\n  Post-scaling stats (first 4 features):")
print(X_scaled[num_cols[:4]].describe().round(3).to_string())


# STEP 5 — EDA  :  CLASS DISTRIBUTION

print("\n" + "=" * 65)
print("  STEP 5 : EDA — CLASS DISTRIBUTION")
print("=" * 65)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Class Distribution — Parkinson's vs Healthy Controls",
             fontsize=14, fontweight="bold", y=1.02)

# Bar chart
labels = ["Healthy (HC)", "Parkinson's (PD)"]
vals   = [counts[0], counts[1]]
bars   = axes[0].bar(labels, vals, color=COLORS, width=0.5,
                     edgecolor="white", linewidth=1.5)
for bar, v in zip(bars, vals):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                 str(v), ha="center", va="bottom", fontweight="bold", fontsize=12)
axes[0].set_ylabel("Number of Samples", fontsize=11)
axes[0].set_title("Sample Count per Class", fontsize=12)
axes[0].set_ylim(0, max(vals) * 1.18)

# Pie chart
wedges, texts, autotexts = axes[1].pie(
    vals, labels=labels, colors=COLORS, autopct="%1.1f%%",
    startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2),
    textprops=dict(fontsize=11)
)
for at in autotexts:
    at.set_fontsize(12)
    at.set_fontweight("bold")
axes[1].set_title("Class Proportion", fontsize=12)

plt.tight_layout()
plt.savefig("plot_01_class_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_01_class_distribution.png")


# STEP 6 — EDA  :  FEATURE DISTRIBUTIONS (histograms per class)

print("\n" + "=" * 65)
print("  STEP 6 : EDA — FEATURE DISTRIBUTIONS")
print("=" * 65)

key_feats = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Shimmer", "NHR",
    "HNR", "RPDE", "DFA", "spread1", "PPE", "D2"
]

fig, axes = plt.subplots(4, 3, figsize=(15, 14))
fig.suptitle("Feature Distributions — PD vs Healthy Controls",
             fontsize=15, fontweight="bold", y=1.01)
axes = axes.flatten()

for i, feat in enumerate(key_feats):
    ax = axes[i]
    for status, label, color in [(0, "Healthy", COLORS[0]),
                                  (1, "PD",      COLORS[1])]:
        data = df_clean.loc[df_clean["status"] == status, feat]
        ax.hist(data, bins=20, alpha=0.6, color=color,
                label=label, edgecolor="white", linewidth=0.5)
    ax.set_title(feat, fontsize=10, fontweight="bold")
    ax.set_xlabel("Value", fontsize=8)
    ax.set_ylabel("Frequency", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig("plot_02_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_02_feature_distributions.png")

# STEP 7 — EDA  :  BOXPLOTS (outlier & spread analysis)

print("\n" + "=" * 65)
print("  STEP 7 : EDA — BOXPLOTS")
print("=" * 65)

fig, axes = plt.subplots(4, 3, figsize=(15, 14))
fig.suptitle("Boxplots by Class — Key Voice Features",
             fontsize=15, fontweight="bold", y=1.01)
axes = axes.flatten()

for i, feat in enumerate(key_feats):
    ax = axes[i]
    data0 = df_clean.loc[df_clean["status"] == 0, feat]
    data1 = df_clean.loc[df_clean["status"] == 1, feat]
    bp = ax.boxplot(
        [data0, data1],
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="black", linewidth=2),
        flierprops=dict(marker="o", markersize=3, alpha=0.5)
    )
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Healthy", "PD"], fontsize=9)
    ax.set_title(feat, fontsize=10, fontweight="bold")
    ax.set_ylabel("Value", fontsize=8)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig("plot_03_boxplots.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_03_boxplots.png")


# STEP 8 — EDA  :  CORRELATION HEATMAP

print("\n" + "=" * 65)
print("  STEP 8 : EDA — CORRELATION HEATMAP")
print("=" * 65)

corr = df_clean[num_cols + ["status"]].corr()

fig, ax = plt.subplots(figsize=(16, 13))
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(230, 20, as_cmap=True)

sns.heatmap(
    corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
    square=True, linewidths=0.4, annot=True, fmt=".2f",
    annot_kws={"size": 7}, ax=ax,
    cbar_kws={"shrink": 0.8, "label": "Pearson r"}
)
ax.set_title("Feature Correlation Matrix (Lower Triangle)",
             fontsize=14, fontweight="bold", pad=15)
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.tick_params(axis="y", rotation=0,  labelsize=8)

plt.tight_layout()
plt.savefig("plot_04_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_04_correlation_heatmap.png")



# STEP 9 — EDA  :  TOP FEATURES CORRELATED WITH TARGET

print("\n" + "=" * 65)
print("  STEP 9 : EDA — TARGET CORRELATION RANKING")
print("=" * 65)

target_corr = (df_clean[num_cols + ["status"]]
               .corr()["status"]
               .drop("status")
               .sort_values(key=abs, ascending=False))

print("\n  Feature correlations with 'status' (|r|, descending):")
for feat, val in target_corr.items():
    bar = "█" * int(abs(val) * 30)
    print(f"  {feat:<28} {val:+.4f}  {bar}")

fig, ax = plt.subplots(figsize=(10, 7))
colors_bar = [COLORS[1] if v > 0 else COLORS[0] for v in target_corr]
bars = ax.barh(target_corr.index[::-1], target_corr.values[::-1],
               color=colors_bar[::-1], edgecolor="white", linewidth=0.8)
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("Pearson Correlation with Status (PD=1)", fontsize=11)
ax.set_title("Feature Correlation with Target Variable",
             fontsize=13, fontweight="bold")
ax.tick_params(labelsize=9)

# Annotate bars
for bar, val in zip(bars, target_corr.values[::-1]):
    xpos = bar.get_width() + 0.005 if val >= 0 else bar.get_width() - 0.005
    ax.text(xpos, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center",
            ha="left" if val >= 0 else "right", fontsize=7.5)

plt.tight_layout()
plt.savefig("plot_05_target_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved → plot_05_target_correlation.png")



# STEP 10 — EDA  :  PAIRPLOT (top 5 features)

print("\n" + "=" * 65)
print("  STEP 10 : EDA — PAIRPLOT (Top 5 Features)")
print("=" * 65)

top5 = target_corr.abs().nlargest(5).index.tolist()
print(f"  Top 5 features by |correlation|: {top5}")

pair_df = df_clean[top5 + ["status"]].copy()
pair_df["Class"] = pair_df["status"].map({0: "Healthy", 1: "Parkinson's"})

pair_grid = sns.pairplot(
    pair_df.drop(columns=["status"]),
    hue="Class",
    palette={"Healthy": COLORS[0], "Parkinson's": COLORS[1]},
    plot_kws=dict(alpha=0.55, edgecolor="none", s=25),
    diag_kind="kde",
    corner=True
)
pair_grid.figure.suptitle(
    "Pairplot — Top 5 Features Most Correlated with PD",
    y=1.01, fontsize=13, fontweight="bold"
)
pair_grid.savefig("plot_06_pairplot.png", dpi=130, bbox_inches="tight")
plt.close()
print("  Saved → plot_06_pairplot.png")



# STEP 11 — EDA  :  VIOLIN PLOTS (distribution shape)

print("\n" + "=" * 65)
print("  STEP 11 : EDA — VIOLIN PLOTS")
print("=" * 65)

# Standardize for fair visual comparison on same axis
scaler_v = StandardScaler()
scaled_top = pd.DataFrame(
    scaler_v.fit_transform(df_clean[top5]),
    columns=top5
)
scaled_top["status"] = df_clean["status"].values
melt_df = scaled_top.melt(id_vars="status", var_name="Feature", value_name="Scaled Value")
melt_df["Class"] = melt_df["status"].map({0: "Healthy", 1: "Parkinson's"})

fig, ax = plt.subplots(figsize=(13, 6))
sns.violinplot(
    data=melt_df, x="Feature", y="Scaled Value", hue="Class",
    split=True, inner="quart",
    palette={"Healthy": COLORS[0], "Parkinson's": COLORS[1]},
    linewidth=1.1, ax=ax
)
ax.set_title("Violin Plots — Top 5 Features (Standardised)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Feature", fontsize=11)
ax.set_ylabel("Standardised Value", fontsize=11)
ax.tick_params(axis="x", rotation=20, labelsize=9)
ax.legend(title="Class", fontsize=9)
plt.tight_layout()
plt.savefig("plot_07_violin_plots.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → plot_07_violin_plots.png")



# STEP 12 — EDA SUMMARY

print("\n" + "=" * 65)
print("  STEP 12 : EDA SUMMARY")
print("=" * 65)

print(f"""
  Dataset Overview
  ─────────────────────────────────────────────────────────────
  Total samples      : {df.shape[0]}
  Features           : {len(num_cols)}  (all numerical, no categoricals)
  Target classes     : Healthy=0 ({counts[0]}), PD=1 ({counts[1]})
  Class imbalance    : {pct[1]:.1f}% PD  →  SMOTE recommended before training
  Missing values     : None (median imputation verified)

  Key EDA Findings
  ─────────────────────────────────────────────────────────────
  Top correlated features with PD diagnosis:
""")
for rank, (feat, val) in enumerate(target_corr.abs().nlargest(5).items(), 1):
    direction = "↑ in PD" if target_corr[feat] > 0 else "↓ in PD"
    print(f"    {rank}. {feat:<28}  |r|={val:.3f}  ({direction})")


print("  All EDA plots saved successfully.")
print("=" * 65)
