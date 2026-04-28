"""
07_additional_analyses.py
Dengue Severity Classifier — V1

Four additional analyses to strengthen the paper:
  #1  NRI / IDI  — XGBoost vs WHO-count comparator
  #2  WHO warning sign prevalence chart (bar, train+val combined)
  #3  SHAP dependence plots — HCT, Age, AST (top 3 predictors)
  #4  Threshold sensitivity table (0.30 / Youden / 0.70)

Run AFTER 06_results_summary.py.
Outputs:
  outputs/tables/nri_idi_results.csv
  outputs/tables/threshold_sensitivity.csv
  outputs/figures/who_prevalence_bar.png
  outputs/figures/shap_dependence_hct.png
  outputs/figures/shap_dependence_age.png
  outputs/figures/shap_dependence_ast.png
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import warnings
import sys
from pathlib import Path
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

BASE       = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
OUT_MODELS = BASE / "outputs" / "models"
OUT_FIGS   = BASE / "outputs" / "figures"
OUT_TABLES = BASE / "outputs" / "tables"

sys.path.insert(0, str(BASE / "scripts"))
from utils import compute_metrics

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size':   10,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'figure.dpi':  100,
})

print("=" * 70)
print("07_additional_analyses.py  --  Dengue Severity Classifier V1")
print("=" * 70)

# ── LOAD ──────────────────────────────────────────────────────────────────────
with open(OUT_MODELS / 'preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)
with open(OUT_MODELS / 'trained_models.pkl', 'rb') as f:
    models = pickle.load(f)
with open(OUT_MODELS / 'validation_probs.pkl', 'rb') as f:
    val_data = pickle.load(f)

X_train         = data['X_train']
X_val           = data['X_val']
y_val           = np.array(val_data['y_val'])
probs_dict      = val_data['probs']
thresholds      = val_data['thresholds']
xgb_model       = models['xgb_final']

xgb_prob        = np.array(probs_dict['XGBoost'])
who_count_prob  = np.array(probs_dict['WHO-count'])
xgb_thr         = thresholds['XGBoost']

# ── #1  NRI / IDI ─────────────────────────────────────────────────────────────
print("\n[#1]  Net Reclassification Improvement (NRI) & IDI")
print("      Comparing XGBoost vs WHO-count (reference)")
print("-" * 60)

def nri_idi(y_true, p_new, p_ref):
    """
    Continuous (non-categorical) NRI and IDI.
    p_new: probabilities from new model
    p_ref: probabilities from reference model
    Returns: cNRI, NRI_events, NRI_nonevents, IDI
    """
    y      = np.array(y_true)
    events     = y == 1
    nonevents  = y == 0

    # NRI (continuous): no threshold needed
    # For events:   fraction where p_new > p_ref  minus fraction where p_new < p_ref
    # For non-events: fraction where p_new < p_ref minus fraction where p_new > p_ref
    diff = p_new - p_ref

    nri_events    = (np.sum(diff[events] > 0) - np.sum(diff[events] < 0)) / events.sum()
    nri_nonevents = (np.sum(diff[nonevents] < 0) - np.sum(diff[nonevents] > 0)) / nonevents.sum()
    cNRI = nri_events + nri_nonevents

    # IDI
    is_new = np.mean(p_new[events]) - np.mean(p_new[nonevents])
    is_ref = np.mean(p_ref[events]) - np.mean(p_ref[nonevents])
    IDI    = is_new - is_ref

    return round(cNRI, 4), round(nri_events, 4), round(nri_nonevents, 4), round(IDI, 4)


cNRI, nri_ev, nri_nev, IDI = nri_idi(y_val, xgb_prob, who_count_prob)

# Bootstrap 95% CI for IDI (1000 reps)
np.random.seed(42)
n_boot     = 1000
idi_boot   = []
nri_boot   = []
for _ in range(n_boot):
    idx = np.random.choice(len(y_val), len(y_val), replace=True)
    if y_val[idx].sum() < 2 or (1 - y_val[idx]).sum() < 2:
        continue
    cn, _, _, idi_b = nri_idi(y_val[idx], xgb_prob[idx], who_count_prob[idx])
    idi_boot.append(idi_b)
    nri_boot.append(cn)

idi_ci  = (round(np.percentile(idi_boot,  2.5), 4),
           round(np.percentile(idi_boot, 97.5), 4))
nri_ci  = (round(np.percentile(nri_boot,  2.5), 4),
           round(np.percentile(nri_boot, 97.5), 4))

print(f"  Continuous NRI : {cNRI}  (95%CI {nri_ci[0]} to {nri_ci[1]})")
print(f"    NRI events   : {nri_ev}")
print(f"    NRI nonevents: {nri_nev}")
print(f"  IDI            : {IDI}  (95%CI {idi_ci[0]} to {idi_ci[1]})")

nri_idi_df = pd.DataFrame([{
    'Comparison':       'XGBoost vs WHO-count',
    'cNRI':             cNRI,
    'cNRI_CI_lower':    nri_ci[0],
    'cNRI_CI_upper':    nri_ci[1],
    'NRI_events':       nri_ev,
    'NRI_nonevents':    nri_nev,
    'IDI':              IDI,
    'IDI_CI_lower':     idi_ci[0],
    'IDI_CI_upper':     idi_ci[1],
}])
nri_idi_df.to_csv(OUT_TABLES / 'nri_idi_results.csv', index=False)
print(f"[SAVE]  NRI/IDI -> outputs/tables/nri_idi_results.csv")

# ── #2  WHO WARNING SIGN PREVALENCE CHART ─────────────────────────────────────
print("\n[#2]  WHO Warning Sign Prevalence Distribution")
print("-" * 60)

X_who_train = data['X_train_who']
X_who_val   = data['X_val_who']

counts_train = X_who_train.fillna(0).sum(axis=1).astype(int)
counts_val   = X_who_val.fillna(0).sum(axis=1).astype(int)
counts_all   = pd.concat([counts_train, counts_val], ignore_index=True)

freq    = counts_all.value_counts().sort_index()
total_n = len(counts_all)

print(f"  Total patients: {total_n}")
for k, v in freq.items():
    pct = round(v / total_n * 100, 1)
    print(f"  {k} warning signs: n={v} ({pct}%)")

# Bar chart
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    freq.index, freq.values,
    color='#4575b4', edgecolor='white', linewidth=0.5, width=0.6
)
# Annotate bars
for bar, val in zip(bars, freq.values):
    pct = round(val / total_n * 100, 1)
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.5,
        f'{val}\n({pct}%)',
        ha='center', va='bottom', fontsize=9
    )

ax.set_xlabel('Number of WHO 2009 Warning Signs at Admission', fontsize=11)
ax.set_ylabel('Number of Patients', fontsize=11)
ax.set_title(
    'WHO 2009 Warning Sign Prevalence at Hospital Admission\n'
    f'Full cohort (n={total_n}; train n={len(counts_train)}, validate n={len(counts_val)})',
    fontsize=11
)
ax.set_xticks(freq.index)
ax.set_ylim(0, freq.max() * 1.2)

# Highlight the zero-sign bar
bars[0].set_color('#d73027')

# Annotation box
zero_pct = round(freq.get(0, 0) / total_n * 100, 1)
ax.annotate(
    f'{zero_pct}% of patients\nhad zero warning signs',
    xy=(0, freq.get(0, 0)),
    xytext=(1.5, freq.get(0, 0) * 0.85),
    arrowprops=dict(arrowstyle='->', color='#d73027', lw=1.5),
    fontsize=9, color='#d73027'
)

plt.tight_layout()
prev_path = OUT_FIGS / 'who_prevalence_bar.png'
plt.savefig(prev_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[SAVE]  WHO prevalence bar -> outputs/figures/who_prevalence_bar.png")

# ── #3  SHAP DEPENDENCE PLOTS ─────────────────────────────────────────────────
print("\n[#3]  SHAP Dependence Plots (HCT, Age, AST)")
print("-" * 60)

explainer   = shap.TreeExplainer(xgb_model)
shap_values = np.array(explainer.shap_values(X_train))
print(f"  SHAP values computed: {shap_values.shape}")

DEPENDENCE_FEATURES = {
    '19_2_2_Baseline_HCT':  ('Haematocrit — Baseline (%)', 'shap_dependence_hct.png'),
    '1_Age_in_years':       ('Age (years)',                 'shap_dependence_age.png'),
    '19_4_1_On_admission':  ('AST at Admission (U/L)',      'shap_dependence_ast.png'),
}

for col, (label, fname) in DEPENDENCE_FEATURES.items():
    if col not in X_train.columns:
        print(f"  [WARN] {col} not found — skipping")
        continue

    feat_idx  = list(X_train.columns).index(col)
    feat_vals = X_train[col].values
    shap_vals = shap_values[:, feat_idx]

    # Remove NaNs
    mask      = ~np.isnan(feat_vals)
    fv        = feat_vals[mask]
    sv        = shap_vals[mask]

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(fv, sv, c=sv, cmap='RdBu_r', alpha=0.7,
                    edgecolors='none', s=40, vmin=-max(abs(sv)), vmax=max(abs(sv)))
    plt.colorbar(sc, ax=ax, label='SHAP value')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')

    # Lowess-style moving average
    sort_idx  = np.argsort(fv)
    fv_sorted = fv[sort_idx]
    sv_sorted = sv[sort_idx]
    window    = max(5, len(fv) // 10)
    ma        = pd.Series(sv_sorted).rolling(window, center=True, min_periods=1).mean()
    ax.plot(fv_sorted, ma, color='black', linewidth=1.5, label='Moving avg')

    ax.set_xlabel(label, fontsize=11)
    ax.set_ylabel('SHAP value\n(positive = higher severe risk)', fontsize=10)
    ax.set_title(
        f'SHAP Dependence — {label}\n'
        'XGBoost training cohort (Oct-Dec 2025, n=112)',
        fontsize=11
    )
    ax.legend(fontsize=8)
    plt.tight_layout()
    dep_path = OUT_FIGS / fname
    plt.savefig(dep_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVE]  Dependence plot ({label}) -> outputs/figures/{fname}")

# ── #4  THRESHOLD SENSITIVITY TABLE ───────────────────────────────────────────
print("\n[#4]  Threshold Sensitivity Table (XGBoost)")
print("-" * 60)

thr_scenarios = {
    'High sensitivity (0.30)': 0.30,
    'Youden-optimal':          xgb_thr,
    'High specificity (0.70)': 0.70,
}

thr_rows = []
print(f"  {'Scenario':<28} {'Thr':>6} {'Sens':>7} {'Spec':>7} {'PPV':>7} {'NPV':>7} {'Bal.Acc':>9}")
print("  " + "-" * 68)
for scenario, thr in thr_scenarios.items():
    m = compute_metrics(y_val, xgb_prob, threshold=thr)
    print(f"  {scenario:<28} {thr:>6.2f} {m['sensitivity']:>7.4f} "
          f"{m['specificity']:>7.4f} {m['ppv']:>7.4f} "
          f"{m['npv']:>7.4f} {m['balanced_accuracy']:>9.4f}")
    thr_rows.append({
        'Scenario':         scenario,
        'Threshold':        round(thr, 3),
        'Sensitivity':      m['sensitivity'],
        'Specificity':      m['specificity'],
        'PPV':              m['ppv'],
        'NPV':              m['npv'],
        'Balanced_Acc':     m['balanced_accuracy'],
        'AUC':              m['auc'],
    })

thr_df = pd.DataFrame(thr_rows)
thr_df.to_csv(OUT_TABLES / 'threshold_sensitivity.csv', index=False)
print(f"\n[SAVE]  Threshold table -> outputs/tables/threshold_sensitivity.csv")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("07_additional_analyses.py  COMPLETE")
print("New outputs:")
print("  outputs/tables/nri_idi_results.csv")
print("  outputs/tables/threshold_sensitivity.csv")
print("  outputs/figures/who_prevalence_bar.png")
print("  outputs/figures/shap_dependence_hct.png")
print("  outputs/figures/shap_dependence_age.png")
print("  outputs/figures/shap_dependence_ast.png")
print("=" * 70)
