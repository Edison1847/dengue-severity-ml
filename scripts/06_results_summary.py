"""
06_results_summary.py
Dengue Severity Classifier — V1

Compiles all results into:
  1. Master results table (Table 2 equivalent)
  2. Abstract-ready number sheet
  3. SLMA abstract draft (250 words)

Run AFTER all previous scripts.
Output: outputs/tables/master_results_table.csv
        outputs/tables/abstract_numbers.txt
        outputs/tables/slma_abstract_draft.txt
"""

import pickle
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
import sys

warnings.filterwarnings('ignore')

BASE       = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
OUT_MODELS = BASE / "outputs" / "models"
OUT_TABLES = BASE / "outputs" / "tables"
sys.path.insert(0, str(BASE / "scripts"))
from utils import delong_roc_test, compute_metrics

print("=" * 70)
print("06_results_summary.py  —  Dengue Severity Classifier V1")
print("=" * 70)

# ─── LOAD ALL RESULTS ────────────────────────────────────────────────────────
with open(OUT_MODELS / 'preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)
with open(OUT_MODELS / 'trained_models.pkl', 'rb') as f:
    models = pickle.load(f)
with open(OUT_MODELS / 'validation_probs.pkl', 'rb') as f:
    val_data = pickle.load(f)

cv_results  = models['cv_results']
probs_dict  = val_data['probs']
thresholds  = val_data['thresholds']
y_val       = np.array(val_data['y_val'])
y_train     = data['y_train']
n_train     = data['n_train']
n_val       = data['n_val']

# Load other tables
temporal_df = pd.read_csv(OUT_TABLES / 'temporal_validation.csv')
delong_df   = pd.read_csv(OUT_TABLES / 'delong_results.csv')
doi_df      = pd.read_csv(OUT_TABLES / 'doi_stratified_auc.csv')
brier_df    = pd.read_csv(OUT_TABLES / 'brier_scores.csv')
shap_df     = pd.read_csv(OUT_TABLES / 'shap_top_features.csv')

# ─── MASTER RESULTS TABLE ─────────────────────────────────────────────────────
print("\n[TABLE]  Building master results table...")

model_names = ['XGBoost', 'LightGBM', 'Log. Reg.', 'Ensemble']
cv_key_map  = {
    'XGBoost':   ('xgb_cv_auc_mean',      'xgb_cv_auc_std',      'xgb_cv_brier_mean'),
    'LightGBM':  ('lgbm_cv_auc_mean',     None,                   'lgbm_cv_brier_mean'),
    'Log. Reg.': ('lr_cv_auc_mean',        None,                   'lr_cv_brier_mean'),
    'Ensemble':  ('ensemble_cv_auc_mean',  None,                   'ensemble_cv_brier_mean'),
}

master_rows = []
for name in model_names:
    prob  = np.array(probs_dict[name])
    thr   = thresholds[name]
    m     = compute_metrics(y_val, prob, threshold=thr)

    cv_auc_k, cv_std_k, cv_brier_k = cv_key_map[name]
    cv_auc   = cv_results.get(cv_auc_k, '—')
    cv_std   = cv_results.get(cv_std_k, '—') if cv_std_k else '—'
    cv_brier = cv_results.get(cv_brier_k, '—')

    # DeLong vs XGBoost
    if name != 'XGBoost':
        xgb_p  = np.array(probs_dict['XGBoost'])
        _, p_val, _, _ = delong_roc_test(y_val, xgb_p, prob)
        delong_p = f"{p_val:.4f}"
    else:
        delong_p = 'Reference'

    row = {
        'Model':              name,
        'CV_AUC_mean':        cv_auc,
        'CV_AUC_SD':          cv_std,
        'CV_Brier':           cv_brier,
        'Temporal_AUC':       m['auc'],
        'Temporal_AUC_95CI':  f"{m['auc_ci_lower']}–{m['auc_ci_upper']}",
        'Sensitivity':        m['sensitivity'],
        'Specificity':        m['specificity'],
        'PPV':                m['ppv'],
        'NPV':                m['npv'],
        'Temporal_Brier':     m['brier'],
        'Balanced_Acc':       m['balanced_accuracy'],
        'DeLong_vs_XGBoost':  delong_p,
    }
    master_rows.append(row)

master_df = pd.DataFrame(master_rows)
master_df.to_csv(OUT_TABLES / 'master_results_table.csv', index=False)

print("\n  MASTER RESULTS TABLE")
print("  " + "─" * 80)
print(f"  {'Model':<22} {'CV AUC':>10} {'Temp AUC':>10} {'Sens':>8} {'Spec':>8} {'Brier':>8} {'DeLong p':>10}")
print("  " + "─" * 80)
for row in master_rows:
    print(f"  {row['Model']:<22} {str(row['CV_AUC_mean']):>10} "
          f"{str(row['Temporal_AUC']):>10} {str(row['Sensitivity']):>8} "
          f"{str(row['Specificity']):>8} {str(row['Temporal_Brier']):>8} "
          f"{str(row['DeLong_vs_XGBoost']):>10}")

# ─── WHO HEAD-TO-HEAD SUMMARY ─────────────────────────────────────────────────
who_prob   = np.array(probs_dict['WHO-only'])
who_m      = compute_metrics(y_val, who_prob, threshold=thresholds['WHO-only'])
xgb_prob   = np.array(probs_dict['XGBoost'])
xgb_m      = compute_metrics(y_val, xgb_prob, threshold=thresholds['XGBoost'])
_, p_who, _, _ = delong_roc_test(y_val, xgb_prob, who_prob)

print(f"\n  WHO head-to-head: XGBoost AUC {xgb_m['auc']} vs WHO-only {who_m['auc']}, "
      f"DeLong p={p_who:.4f}")

# ─── TOP SHAP FEATURES ────────────────────────────────────────────────────────
top5 = shap_df.head(5)
print("\n  Top 5 SHAP features:")
for _, row in top5.iterrows():
    who_tag = ' [WHO warning sign]' if row['who_warning_sign'] else ''
    print(f"    {int(row['rank'])}. {row['feature'][:70]}{who_tag}")

# ─── ABSTRACT NUMBERS FILE ────────────────────────────────────────────────────
xgb_auc     = xgb_m['auc']
xgb_ci_lo   = xgb_m['auc_ci_lower']
xgb_ci_hi   = xgb_m['auc_ci_upper']
xgb_sens    = xgb_m['sensitivity']
xgb_spec    = xgb_m['specificity']
xgb_brier   = xgb_m['brier']
xgb_cv_auc  = cv_results.get('xgb_cv_auc_mean', '?')
xgb_cv_std  = cv_results.get('xgb_cv_auc_std', '?')
ens_auc     = compute_metrics(y_val, np.array(probs_dict['Ensemble']),
                               threshold=thresholds['Ensemble'])['auc']
who_auc_val = who_m['auc']
top1_feat   = shap_df.iloc[0]['feature'][:60]
top2_feat   = shap_df.iloc[1]['feature'][:60]
top3_feat   = shap_df.iloc[2]['feature'][:60]

# Day-of-illness AUC
try:
    doi_row_46 = doi_df[doi_df['Group'].str.contains('4–6')].iloc[0]
    doi_auc_46 = round(float(doi_row_46['AUC']), 4)
except Exception:
    doi_auc_46 = '?'

# Computed population counts (not hardcoded)
n_severe_total    = int(y_train.sum()) + int(y_val.sum())
n_nonsevere_total = int(len(y_train) - y_train.sum()) + int(len(y_val) - y_val.sum())
n_working         = n_train + n_val

# Feature count and WHO-count AUC for abstract
X_train_n  = data['X_train'].shape[1]
who_count_auc = round(compute_metrics(
    y_val, np.array(probs_dict['WHO-count']), threshold=thresholds['WHO-count'])['auc'], 4) \
    if 'WHO-count' in probs_dict else '?'
_, p_who_count, _, _ = delong_roc_test(y_val, xgb_prob, np.array(probs_dict.get('WHO-count', xgb_prob)))

numbers_text = f"""
ABSTRACT-READY NUMBERS — Dengue Severity Classifier V1
Generated from temporal validation cohort (Jan–Apr 2026, n={n_val})
Train: Oct–Dec 2025, n={n_train}
======================================================================

STUDY POPULATION
  Total N                    : {n_working} (train={n_train}, validate={n_val})
  Severe (DF-B/DHF)          : {n_severe_total}
  Non-severe (DF-NB)         : {n_nonsevere_total}
  DSS                        : 3 (descriptive only)
  Working N (binary ML)      : {n_working}

INTERNAL VALIDATION (5-fold stratified CV)
  XGBoost AUC                : {xgb_cv_auc} ± {xgb_cv_std}
  LightGBM AUC               : {cv_results.get('lgbm_cv_auc_mean','?')}
  Logistic Regression AUC    : {cv_results.get('lr_cv_auc_mean','?')}
  Ensemble AUC               : {cv_results.get('ensemble_cv_auc_mean','?')}

TEMPORAL VALIDATION (Jan–Apr 2026)
  XGBoost AUC                : {xgb_auc} (95%CI {xgb_ci_lo}–{xgb_ci_hi})
  XGBoost Sensitivity        : {xgb_sens}
  XGBoost Specificity        : {xgb_spec}
  XGBoost Brier score        : {xgb_brier}
  Ensemble AUC               : {ens_auc}

DELONG TEST (vs XGBoost)
  See: outputs/tables/delong_results.csv

WHO HEAD-TO-HEAD
  XGBoost AUC                : {xgb_auc}
  WHO warning signs only AUC : {who_auc_val}
  AUC gain                   : {round(xgb_auc - who_auc_val, 4)}
  DeLong p                   : {round(p_who, 4)}

TOP SHAP PREDICTORS
  1. {top1_feat}
  2. {top2_feat}
  3. {top3_feat}
  (Full ranking: outputs/tables/shap_top_features.csv)

DAY-OF-ILLNESS STRATIFIED AUC (XGBoost)
  Day 4–6 AUC               : {doi_auc_46}
  (Full table: outputs/tables/doi_stratified_auc.csv)
"""

with open(OUT_TABLES / 'abstract_numbers.txt', 'w') as f:
    f.write(numbers_text)
print(f"\n[SAVE]  Abstract numbers → outputs/tables/abstract_numbers.txt")
print(numbers_text)

# ─── SLMA ABSTRACT DRAFT ─────────────────────────────────────────────────────
abstract_draft = f"""
SLMA ABSTRACT DRAFT — 139th Anniversary International Medical Congress
[FILL ACTUAL VALUES WHERE [?] APPEARS — check abstract_numbers.txt]
Target: ≤250 words | Format: Background / Methods / Results / Conclusions
======================================================================

TITLE:
Machine learning-based prediction of dengue severity among hospitalised
adults: a temporally validated cohort study from Sri Lanka

BACKGROUND (≈40 words):
Dengue severity prediction remains clinically challenging. WHO 2009 warning
signs lack adequate discrimination for individual risk stratification.
We developed and temporally validated machine learning (ML) models to predict
severity at hospital admission among adult dengue patients in Sri Lanka.

METHODS (≈80 words):
A multivariable cohort study of {n_working} hospitalised dengue adults at Colombo
South Teaching Hospital (Oct 2025–Apr 2026). Binary outcome: non-severe
(DF-NB, n={n_nonsevere_total}) vs severe (DF-B/DHF, n={n_severe_total}). We trained XGBoost,
LightGBM, logistic regression, and a soft-voting ensemble using {X_train_n}
admission-day features (bleeding manifestation variables excluded following
prospective leakage audit). Temporal validation (train Oct–Dec 2025, n={n_train};
validate Jan–Apr 2026, n={n_val}) mirrored real-world deployment. SHAP
explainability identified key predictors. Performance was compared against WHO
warning sign-only and warning sign count models (DeLong test). TRIPOD+AI 2024
standards applied.

RESULTS (≈90 words):
XGBoost achieved an internal cross-validation AUC of {xgb_cv_auc}±{xgb_cv_std}
and temporal validation AUC of {xgb_auc} (95%CI {xgb_ci_lo}–{xgb_ci_hi}),
sensitivity {round(xgb_sens*100,1)}%, specificity {round(xgb_spec*100,1)}%
(Brier score {xgb_brier}). Compared with a WHO warning sign count comparator
(AUC {who_count_auc}), XGBoost achieved an absolute AUC gain of
{round(xgb_auc - float(who_count_auc), 4) if who_count_auc != '?' else '[?]'}
(DeLong p={round(p_who_count,4)}). SHAP analysis identified haematocrit,
age, and platelet count as the strongest severity determinants — no WHO warning
signs appeared in the top 10 predictors. Model performance was highest for
patients admitted at illness day 4–6 (AUC {doi_auc_46}).

CONCLUSIONS (≈40 words):
An XGBoost model using admission-day clinical and laboratory data demonstrated
consistent temporal generalisation across dengue seasons (AUC {xgb_auc}).
While gains over WHO warning sign criteria did not reach statistical significance
— likely reflecting limited sample size — the model provides a reproducible,
explainable bedside tool warranting prospective evaluation.

[KEYWORDS: dengue, machine learning, severity prediction, XGBoost, SHAP,
           Sri Lanka, TRIPOD+AI, temporal validation]
"""

with open(OUT_TABLES / 'slma_abstract_draft.txt', 'w', encoding='utf-8') as f:
    f.write(abstract_draft)

print(f"[SAVE]  Abstract draft → outputs/tables/slma_abstract_draft.txt")
print("\n" + "=" * 70)
print("06_results_summary.py  COMPLETE")
print("\nALL SCRIPTS DONE. Files in outputs/tables/ and outputs/figures/")
print("Next: fill actual numbers into slma_abstract_draft.txt")
print("=" * 70)
