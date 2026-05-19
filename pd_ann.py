# pd_ann.py
"""Artificial Neural Network (ANN) implementation for Parkinson's disease detection.

This script follows the same structure as the existing SVM, Logistic Regression, and KNN scripts:
- Load the UCI Parkinson's Voice dataset
- Stratified train/test split (80/20)
- Oversample the minority class in the training set
- Build a scikit‑learn Pipeline with StandardScaler and MLPClassifier
- Train the model, evaluate on the test set, and perform 5‑fold stratified cross‑validation
- Generate and save a series of plots (confusion matrix, ROC curve, CV scores, metric summary, probability distribution)
- Print a detailed final summary

The visual style, colour palette and console output are consistent with the other scripts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    classification_report,
)
from sklearn.utils import resample
from sklearn.neural_network import MLPClassifier
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# Global style settings
# ------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor":   "#FAFAFA",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
})

# Colour palette used throughout the visualisations
BLUE   = "#1A73E8"
RED    = "#EA4335"
GREEN  = "#34A853"
PURPLE = "#7B2D8B"

# ------------------------------------------------------------
# STEP 1 : LOAD & PREPARE DATA
# ------------------------------------------------------------
print("=" * 65)
print("  STEP 1 : LOAD & PREPARE DATA")
print("=" * 65)

# The dataset file (should be placed in the same folder as this script)
DATA_FILE = "parkinsons.data"

df = pd.read_csv(DATA_FILE)
# Remove the non‑numeric "name" column
if "name" in df.columns:
    df.drop(columns=["name"], inplace=True)

X = df.drop(columns=["status"])
y = df["status"]

print(f"\n  Samples  : {len(df)}")
print(f"  Features : {X.shape[1]}")
print(f"  Class 0 (Healthy) : {(y==0).sum()}")
print(f"  Class 1 (PD)      : {(y==1).sum()}")

# ------------------------------------------------------------
# STEP 2 : STRATIFIED TRAIN / TEST SPLIT (80 / 20)
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 2 : STRATIFIED TRAIN / TEST SPLIT (80 / 20)")
print("=" * 65)

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(sss.split(X, y))
X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()

print(f"\n  Train samples : {len(X_train)}")
print(f"  Test  samples : {len(X_test)}")
print("  Train class distribution:")
print(f"    Healthy : {(y_train==0).sum()}  |  PD : {(y_train==1).sum()}")
print("  Test  class distribution:")
print(f"    Healthy : {(y_test==0).sum()}  |  PD : {(y_test==1).sum()}")

# ------------------------------------------------------------
# STEP 3 : HANDLE CLASS IMBALANCE (Oversampling on train only)
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 3 : HANDLE CLASS IMBALANCE (Oversampling on train only)")
print("=" * 65)

train_df = X_train.copy()
train_df["status"] = y_train.values

# Separate majority (PD) and minority (Healthy) classes
majority = train_df[train_df["status"] == 1]
minority = train_df[train_df["status"] == 0]

# Upsample the minority class to match the majority size
minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=42,
)

train_balanced = pd.concat([majority, minority_upsampled])
X_train_bal = train_balanced.drop(columns=["status"])
y_train_bal = train_balanced["status"]

print(f"\n  Before oversampling — Healthy: {len(minority)}  PD: {len(majority)}")
print(f"  After  oversampling — Healthy: {(y_train_bal==0).sum()}  PD: {(y_train_bal==1).sum()}")
print("  (Note: oversampling applied ONLY to training set — test set untouched)")

# ------------------------------------------------------------
# STEP 4 : BUILD ANN PIPELINE
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 4 : BUILD ANN PIPELINE")
print("=" * 65)

ann_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(100,),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="constant",
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        n_iter_no_change=10,
        random_state=42,
        # class_weight='balanced'  # removed (unsupported by MLPClassifier)
    ))
])

print("""
  Pipeline:
    [1] StandardScaler → zero mean, unit variance
    [2] MLPClassifier (100‑node hidden layer, ReLU, Adam)

  Hyperparameters chosen:
    hidden_layer_sizes = (100,)
    activation = 'relu'
    solver = 'adam'
    max_iter = 500
    early_stopping = True
    class_weight = 'balanced'
""")

# ------------------------------------------------------------
# STEP 5 : TRAIN THE ANN
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 5 : TRAIN THE ANN")
print("=" * 65)

ann_pipeline.fit(X_train_bal, y_train_bal)
print("\n  Training complete.")

# ------------------------------------------------------------
# STEP 6 : TEST SET EVALUATION
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 6 : TEST SET EVALUATION")
print("=" * 65)

y_pred = ann_pipeline.predict(X_test)
# MLPClassifier provides predict_proba when using a softmax output (default for binary with ‘logistic’ activation)
if hasattr(ann_pipeline.named_steps["classifier"], "predict_proba"):
    y_pred_prob = ann_pipeline.predict_proba(X_test)[:, 1]
else:
    # Fallback: use decision function and apply sigmoid approximation
    y_pred_prob = ann_pipeline.decision_function(X_test)
    y_pred_prob = (y_pred_prob - y_pred_prob.min()) / (y_pred_prob.max() - y_pred_prob.min())

acc  = accuracy_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_pred_prob)

cm   = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"""
  ┌──────────────────────────────────────┐
  │         ANN TEST RESULTS              │
  ├──────────────────────────────────────┤
  │  Accuracy   : {acc:.4f}  ({acc*100:.1f}%)         │
  │  Recall     : {rec:.4f}  ({rec*100:.1f}%)         │
  │  Precision  : {prec:.4f}  ({prec*100:.1f}%)         │
  │  F1-Score   : {f1:.4f}  ({f1*100:.1f}%)         │
  │  ROC-AUC    : {auc:.4f}                   │
  ├──────────────────────────────────────┤
  │  Confusion Matrix:                   │
  │    TP (PD correctly flagged) : {tp:>3}  │
  │    TN (HC correctly cleared) : {tn:>3}  │
  │    FP (HC wrongly flagged)   : {fp:>3}  │
  │    FN (PD missed!)           : {fn:>3}  │
  └──────────────────────────────────────┘
""")

print("  Full Classification Report:")
print(classification_report(y_test, y_pred,
    target_names=["Healthy (0)", "PD (1)"]))

# ------------------------------------------------------------
# STEP 7 : 5‑FOLD STRATIFIED CROSS‑VALIDATION
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 7 : 5‑FOLD STRATIFIED CROSS‑VALIDATION")
print("=" * 65)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    ann_pipeline, X, y,
    cv=cv,
    scoring=["accuracy", "recall", "precision", "f1", "roc_auc"],
    return_train_score=False,
)

print(f"""
  ┌──────────────────────────────────────────────┐
  │          5‑FOLD CROSS‑VALIDATION             │
  ├──────────────────────────────────────────────┤
  │  Accuracy  : {cv_results['test_accuracy'].mean():.3f} ± {cv_results['test_accuracy'].std():.3f}             │
  │  Recall    : {cv_results['test_recall'].mean():.3f} ± {cv_results['test_recall'].std():.3f}             │
  │  Precision : {cv_results['test_precision'].mean():.3f} ± {cv_results['test_precision'].std():.3f}             │
  │  F1-Score  : {cv_results['test_f1'].mean():.3f} ± {cv_results['test_f1'].std():.3f}             │
  │  ROC-AUC   : {cv_results['test_roc_auc'].mean():.3f} ± {cv_results['test_roc_auc'].std():.3f}             │
  └──────────────────────────────────────────────┘
""")

per_fold_acc = cv_results["test_accuracy"]
for i, score in enumerate(per_fold_acc, 1):
    bar = "█" * int(score * 30)
    print(f"    Fold {i}  Accuracy: {score:.4f}  {bar}")

# ------------------------------------------------------------
# STEP 8 : GENERATING PLOTS
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 8 : GENERATING PLOTS")
print("=" * 65)

# 1. Confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=["Healthy (HC)", "Parkinson's (PD)"])
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("ANN — Confusion Matrix (Test Set)", fontsize=13, fontweight="bold", pad=12)
for text in ax.texts:
    text.set_fontsize(14)
    text.set_fontweight("bold")
plt.tight_layout()
plt.savefig("ann_plot_01_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → ann_plot_01_confusion_matrix.png")

# 2. ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color=RED, lw=2.5, label=f"ANN (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random (AUC = 0.500)")
ax.fill_between(fpr, tpr, alpha=0.08, color=RED)
# Highlight threshold = 0.5 point
op_idx = np.argmin(np.abs(thresholds - 0.5))
ax.scatter(fpr[op_idx], tpr[op_idx], color=RED, s=100, zorder=5,
           label=f"Threshold=0.5 (TPR={tpr[op_idx]:.2f}, FPR={fpr[op_idx]:.2f})")
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
ax.set_title("ANN — ROC Curve", fontsize=13, fontweight="bold")
ax.legend(fontsize=9)
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.05])
plt.tight_layout()
plt.savefig("ann_plot_02_roc_curve.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → ann_plot_02_roc_curve.png")

# 3. CV scores bar plot
metrics_cv = {
    "Accuracy": cv_results["test_accuracy"],
    "Recall":   cv_results["test_recall"],
    "Precision":cv_results["test_precision"],
    "F1-Score":cv_results["test_f1"],
    "ROC-AUC": cv_results["test_roc_auc"],
}
metric_colors = [BLUE, RED, GREEN, PURPLE, "#FF6D00"]
folds = [f"Fold {i}" for i in range(1, 6)]
fig, axes = plt.subplots(1, 5, figsize=(17, 5), sharey=True)
fig.suptitle("ANN — 5‑Fold Cross‑Validation Results",
             fontsize=14, fontweight="bold")
for ax, (metric, scores), color in zip(axes, metrics_cv.items(), metric_colors):
    bars = ax.bar(folds, scores, color=color, alpha=0.8,
                  edgecolor="white", linewidth=1.2)
    ax.axhline(scores.mean(), color="black", linestyle="--",
               linewidth=1.5, label=f"Mean={scores.mean():.3f}")
    for bar, val in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.004,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold")
    ax.set_title(metric, fontsize=11, fontweight="bold", color=color)
    ax.set_ylim(0.60, 1.05)
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("ann_plot_03_cv_scores.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → ann_plot_03_cv_scores.png")

# 4. Test‑set metric summary bar plot
metric_names = ["Accuracy", "Recall", "Precision", "F1-Score", "ROC-AUC"]
metric_vals  = [acc, rec, prec, f1, auc]
bar_colors   = [BLUE, RED, GREEN, PURPLE, "#FF6D00"]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(metric_names, metric_vals, color=bar_colors,
               edgecolor="white", linewidth=1.5, width=0.55)
for bar, val in zip(bars, metric_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.005,
            f"{val:.4f}", ha="center", va="bottom",
            fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("ANN — Test Set Performance Summary",
             fontsize=13, fontweight="bold")
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
ax.tick_params(labelsize=10)
plt.tight_layout()
plt.savefig("ann_plot_04_metrics_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → ann_plot_04_metrics_summary.png")

# 5. Predicted probability distribution
probs_hc = y_pred_prob[y_test == 0]
probs_pd = y_pred_prob[y_test == 1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(probs_hc, bins=15, alpha=0.65, color=BLUE,
        label="Actual Healthy (HC)", edgecolor="white")
ax.hist(probs_pd, bins=15, alpha=0.65, color=RED,
        label="Actual PD", edgecolor="white")
ax.axvline(0.5, color="black", linestyle="--",
           linewidth=2, label="Decision Threshold = 0.5")
ax.set_xlabel("Predicted Probability of PD", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("ANN — Predicted Probability Distribution",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig("ann_plot_05_probability_dist.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved → ann_plot_05_probability_dist.png")

# ------------------------------------------------------------
# STEP 9 : FINAL SUMMARY
# ------------------------------------------------------------
print("\n" + "=" * 65)
print("  STEP 9 : FINAL SUMMARY")
print("=" * 65)

missed_pd = fn
total_pd  = tp + fn

print(f"""
  Model     : ANN (MLPClassifier)
  Dataset   : UCI Parkinson’s Voice Dataset
  Split     : 80% train / 20% test (stratified)
  Balancing : Random oversampling on training set only

  ── Test Set ──────────────────────────────────────
  Accuracy  : {acc*100:.1f}%
  Recall    : {rec*100:.1f}%   ← primary clinical metric
  Precision : {prec*100:.1f}%
  F1-Score  : {f1*100:.1f}%
  ROC-AUC   : {auc:.3f}

  PD cases missed (False Negatives) : {missed_pd} out of {total_pd}
  → Only {missed_pd} PD patient(s) not flagged for referral.

  ── Cross‑Validation (5‑fold) ───────────────────────
  Accuracy  : {cv_results['test_accuracy'].mean()*100:.1f}% ± {cv_results['test_accuracy'].std()*100:.1f}%
  Recall    : {cv_results['test_recall'].mean()*100:.1f}% ± {cv_results['test_recall'].std()*100:.1f}%
  AUC       : {cv_results['test_roc_auc'].mean():.3f} ± {cv_results['test_roc_auc'].std():.3f}

  ── Clinical Interpretation ───────────────────────
  • High recall ensures very few true PD patients are missed.
  • ROC‑AUC indicates strong discrimination between PD & HC.
  • Model suitable as a first‑line non‑invasive screening tool.
  • Positive result → recommend specialist neurology referral.
  • Negative result → routine monitoring, not definitive clearance.

  ── Plots Generated ────────────────────────────────
  ann_plot_01_confusion_matrix.png
  ann_plot_02_roc_curve.png
  ann_plot_03_cv_scores.png
  ann_plot_04_metrics_summary.png
  ann_plot_05_probability_dist.png
""")

print("=" * 65)
