"""
03_validation.py
Dengue Severity Classifier — V1

Temporal validation (Jan–Apr 2026 cohort, n≈114):
  - All 4 primary models + WHO-only model evaluated
  - DeLong test for all AUC pairs vs XGBoost (reference)
  - WHO warning signs head-to-head AUC comparison
  - Day-of-illness stratified AUC (Day 1-3 / 4-6 / 7+)
  - Optimal threshold (Youden J) for sensitivity/specificity

Run AFTER 02_models.py.
Output: outputs/tables/temporal_validation.csv
        outputs/tables/delong_results.csv
        outputs/tables/doi_stratified_auc.csv
"""

import pickle
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
import sys

warnings.filterwarnings('ignore')

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE       = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
OUT_MODELS = BASE / "outputs" / "models"
OUT_TABLES = BASE / "outputs" / "tables"

sys.path.insert(0, str(BASE / "scripts"))
from utils import delong_roc_test, delong_auc_ci, compute_metrics

print("=" * 70)
print("03_validation.py  —  Dengue Severity Classifier V1")
print("=" * 70)

# ─── LOAD ─────────────────────────────────────────────────────────────────────
with open(OUT_MODELS / 'preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)
with open(OUT_MODELS / 'trained_models.pkl', 'rb') as f:
    models = pickle.load(f)

X_val             = data['X_val']
y_val             = data['y_val']
X_val_who         = data['X_val_who']
X_val_who_count   = data['X_val_who_count']
doi_val           = data['doi_val']
cv_results  = models['cv_results']

xgb_model       = models['xgb_final']
lgbm_model      = models['lgbm_final']
lr_model        = models['lr_final']
ensemble_model  = models['ensemble_final']
who_model       = models['xgb_who_final']
who_count_model = models['who_count_lr_final']

print(f"\n[LOAD]  Validation set: {X_val.shape[0]} patients")
print(f"[LOAD]  Outcome distribution: {y_val.value_counts().to_dict()}")

# ─── PREDICT PROBABILITIES ────────────────────────────────────────────────────
probs = {
    'XGBoost':    xgb_model.predict_proba(X_val)[:, 1],
    'LightGBM':   lgbm_model.predict_proba(X_val)[:, 1],
    'Log. Reg.':  lr_model.predict_proba(X_val)[:, 1],
    'Ensemble':   ensemble_model.predict_proba(X_val)[:, 1],
    'WHO-only':   who_model.predict_proba(X_val_who)[:, 1],
    'WHO-count':  who_count_model.predict_proba(X_val_who_count)[:, 1],
}

# ─── OPTIMAL THRESHOLD (Youden J) FOR EACH MODEL ────────────────────────────
def youden_threshold(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    return float(thresholds[best_idx])

thresholds = {name: youden_threshold(y_val, prob)
              for name, prob in probs.items()}

# ─── TEMPORAL VALIDATION METRICS ─────────────────────────────────────────────
print("\n[TEMPORAL VALIDATION]  Jan–Apr 2026 cohort")
print("─" * 70)

cv_auc_map = {
    'XGBoost':   cv_results.get('xgb_cv_auc_mean',        '—'),
    'LightGBM':  cv_results.get('lgbm_cv_auc_mean',       '—'),
    'Log. Reg.': cv_results.get('lr_cv_auc_mean',          '—'),
    'Ensemble':  cv_results.get('ensemble_cv_auc_mean',    '—'),
    'WHO-only':  cv_results.get('who_cv_auc_mean',         '—'),
    'WHO-count': cv_results.get('who_count_cv_auc_mean',   '—'),
}

temporal_rows = []
for name, prob in probs.items():
    thr = thresholds[name]
    m   = compute_metrics(y_val, prob, threshold=thr)
    row = {'Model': name, 'Threshold': round(thr, 3), **m}
    temporal_rows.append(row)

    cv_auc = cv_auc_map.get(name, '—')
    print(f"\n  {name}")
    print(f"    Internal CV AUC : {cv_auc}")
    print(f"    Temporal AUC    : {m['auc']:.4f} (95% CI {m['auc_ci_lower']:.4f}–{m['auc_ci_upper']:.4f})")
    print(f"    Sensitivity     : {m['sensitivity']:.4f}")
    print(f"    Specificity     : {m['specificity']:.4f}")
    print(f"    PPV             : {m['ppv']:.4f}")
    print(f"    NPV             : {m['npv']:.4f}")
    print(f"    Brier score     : {m['brier']:.4f}")
    print(f"    Balanced Acc    : {m['balanced_accuracy']:.4f}")

temporal_df = pd.DataFrame(temporal_rows)

# Add CV AUC column
temporal_df['CV_AUC_mean'] = temporal_df['Model'].map(cv_auc_map)
temporal_df.to_csv(OUT_TABLES / 'temporal_validation.csv', index=False)
print(f"\n[SAVE]  Temporal validation results → outputs/tables/temporal_validation.csv")

# ─── DELONG TESTS — ALL PAIRS VS XGBOOST (reference) ─────────────────────────
print("\n" + "─" * 70)
print("[DELONG TESTS]  All models vs XGBoost (reference)")
print("─" * 70)

xgb_probs = probs['XGBoost']
delong_rows = []

for name, prob in probs.items():
    if name == 'XGBoost':
        continue
    z, p, auc_a, auc_b = delong_roc_test(y_val, xgb_probs, prob)
    sig = '**' if p < 0.01 else ('*' if p < 0.05 else 'ns')
    delong_rows.append({
        'Comparison': f'XGBoost vs {name}',
        'AUC_XGBoost': round(auc_a, 4),
        f'AUC_{name}': round(auc_b, 4),
        'Z_statistic': round(z, 4),
        'P_value': round(p, 4),
        'Significance': sig,
    })
    print(f"  XGBoost ({auc_a:.4f}) vs {name} ({auc_b:.4f}): "
          f"z={z:.3f}, p={p:.4f} {sig}")

delong_df = pd.DataFrame(delong_rows)
delong_df.to_csv(OUT_TABLES / 'delong_results.csv', index=False)
print(f"\n[SAVE]  DeLong results → outputs/tables/delong_results.csv")
print("        (* p<0.05, ** p<0.01, ns = not significant)")

# ─── WHO HEAD-TO-HEAD SUMMARY ─────────────────────────────────────────────────
print("\n" + "─" * 70)
print("[WHO HEAD-TO-HEAD]  ML models vs WHO comparators")
print("─" * 70)

who_auc       = compute_metrics(y_val, probs['WHO-only'])['auc']
who_count_auc = compute_metrics(y_val, probs['WHO-count'])['auc']
print(f"  {'Comparator':<14} {'AUC':>7}   (reference for columns below)")
print(f"  WHO-only (7-feature XGB) : {who_auc:.4f}")
print(f"  WHO-count (LR, 0–7 sum)  : {who_count_auc:.4f}")
print()

for ml_name in ['XGBoost', 'LightGBM', 'Ensemble']:
    ml_auc = compute_metrics(y_val, probs[ml_name])['auc']
    # vs WHO-only (7 features, XGB)
    z_wo, p_wo, _, _ = delong_roc_test(y_val, probs[ml_name], probs['WHO-only'])
    sig_wo = '**' if p_wo < 0.01 else ('*' if p_wo < 0.05 else 'ns')
    # vs WHO-count (LR)
    z_wc, p_wc, _, _ = delong_roc_test(y_val, probs[ml_name], probs['WHO-count'])
    sig_wc = '**' if p_wc < 0.01 else ('*' if p_wc < 0.05 else 'ns')
    print(f"  {ml_name:<12} AUC={ml_auc:.4f} | "
          f"vs WHO-only: gain={ml_auc-who_auc:+.4f} p={p_wo:.4f}{sig_wo} | "
          f"vs WHO-count: gain={ml_auc-who_count_auc:+.4f} p={p_wc:.4f}{sig_wc}")

# Save primary comparisons for downstream scripts
xgb_auc = compute_metrics(y_val, probs['XGBoost'])['auc']
z_who, p_who, _, _ = delong_roc_test(y_val, probs['XGBoost'], probs['WHO-only'])
z_who_c, p_who_c, _, _ = delong_roc_test(y_val, probs['XGBoost'], probs['WHO-count'])
ens_auc = compute_metrics(y_val, probs['Ensemble'])['auc']
z_ens_who, p_ens_who, _, _ = delong_roc_test(y_val, probs['Ensemble'], probs['WHO-only'])
z_ens_who_c, p_ens_who_c, _, _ = delong_roc_test(y_val, probs['Ensemble'], probs['WHO-count'])

# ─── DAY-OF-ILLNESS STRATIFIED AUC ───────────────────────────────────────────
print("\n" + "─" * 70)
print("[DAY-OF-ILLNESS STRATIFIED AUC]  XGBoost on validation set")
print("─" * 70)

doi_groups = {
    'Day 1–3  (early febrile)': (1, 3),
    'Day 4–6  (critical phase)': (4, 6),
    'Day 7+   (recovery)':       (7, 999),
}

doi_rows = []
xgb_probs_arr = np.array(probs['XGBoost'])
y_val_arr     = np.array(y_val)
doi_val_arr   = np.array(doi_val)

for group_name, (lo, hi) in doi_groups.items():
    mask = (doi_val_arr >= lo) & (doi_val_arr <= hi)
    n_group = mask.sum()
    n_pos   = y_val_arr[mask].sum()

    if n_group < 5 or n_pos < 2 or (n_group - n_pos) < 2:
        print(f"  {group_name}: N={n_group}, positives={n_pos} — too few for AUC, skip")
        doi_rows.append({'Group': group_name, 'N': n_group,
                         'N_severe': int(n_pos), 'AUC': 'N/A',
                         'AUC_CI_lower': 'N/A', 'AUC_CI_upper': 'N/A'})
        continue

    auc, ci_lo, ci_hi = delong_auc_ci(y_val_arr[mask], xgb_probs_arr[mask])
    print(f"  {group_name}: N={n_group}, severe={int(n_pos)}, "
          f"AUC={auc:.4f} (95%CI {ci_lo:.4f}–{ci_hi:.4f})")
    doi_rows.append({'Group': group_name, 'N': n_group,
                     'N_severe': int(n_pos),
                     'AUC': auc, 'AUC_CI_lower': ci_lo, 'AUC_CI_upper': ci_hi})

doi_df = pd.DataFrame(doi_rows)
doi_df.to_csv(OUT_TABLES / 'doi_stratified_auc.csv', index=False)
print(f"\n[SAVE]  Day-of-illness AUC → outputs/tables/doi_stratified_auc.csv")

# ─── FINAL SUMMARY FOR ABSTRACT ───────────────────────────────────────────────
print("\n" + "=" * 70)
print("ABSTRACT-READY NUMBERS")
print("=" * 70)
xgb_m = compute_metrics(y_val, probs['XGBoost'],
                         threshold=thresholds['XGBoost'])
print(f"  XGBoost temporal AUC : {xgb_m['auc']:.4f} "
      f"(95%CI {xgb_m['auc_ci_lower']:.4f}–{xgb_m['auc_ci_upper']:.4f})")
print(f"  Sensitivity : {xgb_m['sensitivity']:.4f}")
print(f"  Specificity : {xgb_m['specificity']:.4f}")
print(f"  XGBoost vs WHO-only : z={z_who:.3f}, p={p_who:.4f}")

# Save all probs for subsequent scripts
prob_save = {name: prob.tolist() for name, prob in probs.items()}
with open(OUT_MODELS / 'validation_probs.pkl', 'wb') as f:
    pickle.dump({'probs': prob_save, 'y_val': y_val.tolist(),
                 'thresholds': thresholds}, f, protocol=4)

print("\n" + "=" * 70)
print("03_validation.py  COMPLETE  —  Run 04_shap.py next")
print("=" * 70)
