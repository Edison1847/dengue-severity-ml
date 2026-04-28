"""
05_calibration_dca.py
Dengue Severity Classifier — V1

Calibration and clinical utility analysis on the temporal validation cohort:
  1. Calibration curves (all 4 models) with Brier scores
  2. Decision Curve Analysis (DCA) — all 4 models vs treat-all / treat-none
  3. ROC curves — all models on temporal validation set

Run AFTER 03_validation.py.
Output: outputs/figures/calibration_curves.png
        outputs/figures/roc_curves.png
        outputs/figures/dca_curves.png
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc as sk_auc, brier_score_loss
import warnings
import sys
from pathlib import Path

warnings.filterwarnings('ignore')

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE       = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
OUT_MODELS = BASE / "outputs" / "models"
OUT_FIGS   = BASE / "outputs" / "figures"
OUT_TABLES = BASE / "outputs" / "tables"

sys.path.insert(0, str(BASE / "scripts"))
from utils import decision_curve_analysis

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

print("=" * 70)
print("05_calibration_dca.py  —  Dengue Severity Classifier V1")
print("=" * 70)

# ─── LOAD ─────────────────────────────────────────────────────────────────────
with open(OUT_MODELS / 'validation_probs.pkl', 'rb') as f:
    val_data = pickle.load(f)

probs_dict = val_data['probs']
y_val      = np.array(val_data['y_val'])

# Models to show in main figures (exclude WHO-only from calibration/DCA main figures)
main_models = {
    'XGBoost':   np.array(probs_dict['XGBoost']),
    'LightGBM':  np.array(probs_dict['LightGBM']),
    'Log. Reg.': np.array(probs_dict['Log. Reg.']),
    'Ensemble':  np.array(probs_dict['Ensemble']),
}
who_probs = np.array(probs_dict['WHO-only'])

print(f"\n[LOAD]  Validation N={len(y_val)}  |  Severe: {y_val.sum()}  |  Non-severe: {(y_val==0).sum()}")

# Colour palette
COLOURS = {
    'XGBoost':   '#d73027',
    'LightGBM':  '#4575b4',
    'Log. Reg.': '#74add1',
    'Ensemble':  '#313695',
    'WHO-only':  '#f46d43',
}

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — ROC CURVES (temporal validation cohort)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[ROC]  Generating ROC curves...")

fig, ax = plt.subplots(figsize=(7, 6))

for name, prob in main_models.items():
    fpr, tpr, _ = roc_curve(y_val, prob)
    roc_auc     = sk_auc(fpr, tpr)
    ax.plot(fpr, tpr, color=COLOURS[name], linewidth=2,
            label=f'{name} (AUC={roc_auc:.3f})')

# WHO-only
fpr_who, tpr_who, _ = roc_curve(y_val, who_probs)
roc_auc_who = sk_auc(fpr_who, tpr_who)
ax.plot(fpr_who, tpr_who, color=COLOURS['WHO-only'], linewidth=1.5,
        linestyle='--', label=f'WHO-only (AUC={roc_auc_who:.3f})')

ax.plot([0, 1], [0, 1], color='grey', linestyle=':', linewidth=1, label='Random')
ax.set_xlabel('1 − Specificity (False Positive Rate)')
ax.set_ylabel('Sensitivity (True Positive Rate)')
ax.set_title(
    'ROC Curves — Temporal Validation Cohort\n'
    '(Jan–Apr 2026, n=114; Train: Oct–Dec 2025)',
    fontsize=11,
)
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.01])
plt.tight_layout()
roc_path = OUT_FIGS / 'roc_curves.png'
plt.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[SAVE]  ROC curves → {roc_path}")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — CALIBRATION CURVES
# ══════════════════════════════════════════════════════════════════════════════
print("\n[CALIBRATION]  Generating calibration curves...")

brier_scores = {}
for name, prob in main_models.items():
    brier_scores[name] = round(brier_score_loss(y_val, prob), 4)
brier_scores['WHO-only'] = round(brier_score_loss(y_val, who_probs), 4)

print("  Brier scores:")
for name, bs in brier_scores.items():
    print(f"    {name:<20} {bs}")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()

for ax, (name, prob) in zip(axes, main_models.items()):
    try:
        fraction_pos, mean_pred = calibration_curve(y_val, prob, n_bins=8,
                                                    strategy='quantile')
    except Exception:
        fraction_pos, mean_pred = calibration_curve(y_val, prob, n_bins=5,
                                                    strategy='uniform')
    ax.plot(mean_pred, fraction_pos, marker='o', color=COLOURS[name],
            linewidth=2, markersize=5, label='Calibration')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect')
    ax.set_xlabel('Mean predicted probability')
    ax.set_ylabel('Fraction of positives')
    ax.set_title(f'{name}\nBrier score = {brier_scores[name]}', fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

fig.suptitle(
    'Calibration Curves — Temporal Validation Cohort (Jan–Apr 2026)\n'
    'Perfect calibration = diagonal dashed line',
    fontsize=11, y=1.01,
)
plt.tight_layout()
cal_path = OUT_FIGS / 'calibration_curves.png'
plt.savefig(cal_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[SAVE]  Calibration curves → {cal_path}")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — DECISION CURVE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[DCA]  Running Decision Curve Analysis...")

dca_thresholds = np.arange(0.05, 0.95, 0.01)
dca_results = decision_curve_analysis(
    y_val,
    {name: prob for name, prob in main_models.items()},
    thresholds=dca_thresholds,
)

fig, ax = plt.subplots(figsize=(9, 6))

# Treat-all and treat-none
ax.plot(dca_results['threshold'], dca_results['Treat All'],
        color='grey', linestyle='-', linewidth=1.5, label='Treat All')
ax.plot(dca_results['threshold'], dca_results['Treat None'],
        color='black', linestyle=':', linewidth=1.2, label='Treat None')

for name in main_models:
    nb = dca_results[name]
    # Clip at treat-all and 0 for clarity
    nb_clipped = np.clip(nb, -0.05, None)
    ax.plot(dca_results['threshold'], nb_clipped,
            color=COLOURS[name], linewidth=2, label=name)

ax.set_xlabel('Threshold probability (pt)')
ax.set_ylabel('Net benefit')
ax.set_title(
    'Decision Curve Analysis — Temporal Validation Cohort\n'
    'Net benefit = TP/n − FP/n × pt/(1−pt)',
    fontsize=11,
)
ax.legend(loc='upper right', fontsize=9)
ax.set_xlim([0.04, 0.96])
ax.set_ylim([-0.05, max(dca_results['Treat All']) + 0.05])
ax.axhline(0, color='black', linewidth=0.5)
plt.tight_layout()
dca_path = OUT_FIGS / 'dca_curves.png'
plt.savefig(dca_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[SAVE]  DCA curves → {dca_path}")

# ─── DCA CLINICAL INTERPRETATION ─────────────────────────────────────────────
print("\n[DCA]  Clinical interpretation (threshold range 0.10–0.40):")
clinical_range = (dca_thresholds >= 0.10) & (dca_thresholds <= 0.40)
for name in main_models:
    nb_range = dca_results[name][clinical_range]
    ta_range = dca_results['Treat All'][clinical_range]
    better_than_ta = (nb_range > ta_range).mean() * 100
    print(f"  {name:<20}: mean NB in 10-40% range = {nb_range.mean():.4f}, "
          f"exceeds Treat-All in {better_than_ta:.0f}% of thresholds")

# ─── SAVE BRIER SCORES TABLE ──────────────────────────────────────────────────
brier_df = pd.DataFrame([
    {'Model': name, 'Brier_score': bs}
    for name, bs in brier_scores.items()
])
brier_df.to_csv(OUT_TABLES / 'brier_scores.csv', index=False)
print(f"\n[SAVE]  Brier scores → outputs/tables/brier_scores.csv")

print("\n" + "=" * 70)
print("05_calibration_dca.py  COMPLETE  —  Run 06_results_summary.py next")
print("=" * 70)
