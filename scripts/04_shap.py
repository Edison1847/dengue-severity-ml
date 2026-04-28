"""
04_shap.py
Dengue Severity Classifier — V1

SHAP explainability for the XGBoost primary model:
  1. Beeswarm plot (top 20 features) — publication quality
  2. Waterfall plots (3 patients: correct-severe, correct-non-severe, misclassified)
  3. WHO warning sign SHAP bar chart

All figures exported at 300 DPI.

Run AFTER 03_validation.py.
Output: outputs/figures/shap_beeswarm.png
        outputs/figures/shap_waterfall_*.png
        outputs/figures/shap_who_bar.png
        outputs/tables/shap_top_features.csv
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import shap
import warnings
import sys
from pathlib import Path

warnings.filterwarnings('ignore')

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE       = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
OUT_MODELS = BASE / "outputs" / "models"
OUT_FIGS   = BASE / "outputs" / "figures"
OUT_TABLES = BASE / "outputs" / "tables"
OUT_FIGS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "scripts"))

# Plot style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 100,
})

print("=" * 70)
print("04_shap.py  —  Dengue Severity Classifier V1")
print("=" * 70)

# ─── LOAD ─────────────────────────────────────────────────────────────────────
with open(OUT_MODELS / 'preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)
with open(OUT_MODELS / 'trained_models.pkl', 'rb') as f:
    models = pickle.load(f)
with open(OUT_MODELS / 'validation_probs.pkl', 'rb') as f:
    val_data = pickle.load(f)

X_train     = data['X_train']
X_val       = data['X_val']
y_train     = data['y_train']
y_val       = data['y_val']
who_cols    = data['who_feature_names']
xgb_model   = models['xgb_final']

y_val_arr  = np.array(y_val)
xgb_probs  = np.array(val_data['probs']['XGBoost'])
xgb_thr    = val_data['thresholds']['XGBoost']
xgb_preds  = (xgb_probs >= xgb_thr).astype(int)

print(f"\n[LOAD]  Training set: {X_train.shape}  |  Validation set: {X_val.shape}")

# ─── SHAP EXPLAINER ───────────────────────────────────────────────────────────
print("\n[SHAP]  Computing SHAP values on training set (for feature importance)...")
explainer   = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_train)   # shape: (n_train, n_features)
shap_arr    = np.array(shap_values)

print(f"[SHAP]  SHAP values shape: {shap_arr.shape}")

# Mean |SHAP| per feature
mean_abs_shap = np.abs(shap_arr).mean(axis=0)
shap_df = pd.DataFrame({
    'feature':     X_train.columns,
    'mean_abs_shap': mean_abs_shap,
    'who_warning_sign': [c in who_cols for c in X_train.columns],
}).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)

shap_df['rank'] = shap_df.index + 1
shap_df.to_csv(OUT_TABLES / 'shap_top_features.csv', index=False)
print(f"\n[SHAP]  Top 10 features by mean |SHAP|:")
print(shap_df[['rank', 'feature', 'mean_abs_shap', 'who_warning_sign']].head(10).to_string(index=False))

# ─── FIGURE 1: SHAP BEESWARM PLOT ────────────────────────────────────────────
print("\n[SHAP]  Generating beeswarm plot (top 20 features)...")

TOP_N = 20
top_features = shap_df['feature'].iloc[:TOP_N].tolist()
top_idx      = [list(X_train.columns).index(f) for f in top_features]

shap_top   = shap_arr[:, top_idx]
X_train_top = X_train[top_features].copy()

# Clean up feature names for display
def clean_label(name, max_len=55):
    """Shorten long column names for plot display."""
    name = name.strip()
    # Remove common prefixes like "14.1.1.1. If yes, "
    for prefix in ['If yes, ', 'If the patient ', 'If positive, ']:
        if prefix.lower() in name.lower():
            idx = name.lower().index(prefix.lower())
            name = name[idx + len(prefix):]
    if len(name) > max_len:
        name = name[:max_len - 3] + '...'
    return name

display_labels = [clean_label(f) for f in top_features]

fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(
    shap_top,
    X_train_top,
    feature_names=display_labels,
    plot_type='dot',
    max_display=TOP_N,
    show=False,
    color_bar_label='Feature value',
)
plt.title(
    'SHAP Feature Importance — XGBoost Dengue Severity Classifier\n'
    'Training cohort (Oct–Dec 2025, n=112); Positive SHAP = higher severe probability',
    fontsize=11, pad=12,
)
plt.tight_layout()
beeswarm_path = OUT_FIGS / 'shap_beeswarm.png'
plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"[SAVE]  Beeswarm plot → {beeswarm_path}")

# ─── FIGURE 2: SHAP WATERFALL PLOTS (3 patients) ─────────────────────────────
print("\n[SHAP]  Generating waterfall plots (3 patient examples)...")

# Re-compute SHAP on validation set for patient examples
shap_val = explainer.shap_values(X_val)
shap_val_arr = np.array(shap_val)

correct_severe     = np.where((y_val_arr == 1) & (xgb_preds == 1))[0]
correct_nonsevere  = np.where((y_val_arr == 0) & (xgb_preds == 0))[0]
misclassified      = np.where(y_val_arr != xgb_preds)[0]

patient_examples = {}
if len(correct_severe) > 0:
    patient_examples['Correct — Severe (True Positive)'] = correct_severe[0]
if len(correct_nonsevere) > 0:
    patient_examples['Correct — Non-severe (True Negative)'] = correct_nonsevere[0]
if len(misclassified) > 0:
    patient_examples['Misclassified'] = misclassified[0]

for label, idx in patient_examples.items():
    sv   = shap_val_arr[idx]
    base = float(explainer.expected_value) if not hasattr(explainer.expected_value, '__len__') \
           else float(explainer.expected_value[1])

    # Take top 12 by |SHAP| for this patient
    top_k  = 12
    order  = np.argsort(np.abs(sv))[::-1][:top_k]
    sv_top = sv[order]
    fn_top = [clean_label(X_val.columns[i], max_len=50) for i in order]

    colors = ['#d73027' if v > 0 else '#4575b4' for v in sv_top]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(range(top_k), sv_top[::-1], color=colors[::-1], edgecolor='none', height=0.6)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels(fn_top[::-1], fontsize=8)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP value (impact on severe classification)')
    prob_pct = round(xgb_probs[idx] * 100, 1)
    true_lab = 'Severe' if y_val_arr[idx] == 1 else 'Non-severe'
    pred_lab = 'Severe' if xgb_preds[idx] == 1 else 'Non-severe'
    ax.set_title(
        f'{label}\nTrue: {true_lab} | Predicted: {pred_lab} | P(severe) = {prob_pct}%',
        fontsize=10
    )
    plt.tight_layout()
    safe_label = label.replace(' ', '_').replace('—', '').replace('(', '').replace(')', '')
    wf_path = OUT_FIGS / f'shap_waterfall_{safe_label}.png'
    plt.savefig(wf_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVE]  Waterfall → {wf_path}")

# ─── FIGURE 3: WHO WARNING SIGN SHAP BAR ─────────────────────────────────────
print("\n[SHAP]  Generating WHO warning sign SHAP bar chart...")

who_mask = [c in who_cols for c in X_train.columns]
who_col_indices = [i for i, m in enumerate(who_mask) if m]

if len(who_col_indices) == 0:
    print("[WARN]  No WHO feature columns found in SHAP values — skipping who bar chart")
else:
    who_names  = [X_train.columns[i] for i in who_col_indices]
    who_shap   = mean_abs_shap[who_col_indices]
    who_shap_df = pd.DataFrame({'feature': who_names, 'mean_abs_shap': who_shap})
    who_shap_df = who_shap_df.sort_values('mean_abs_shap', ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(4, len(who_shap_df) * 0.35)))
    colors = ['#d73027' if v >= who_shap.mean() else '#4393c3' for v in who_shap_df['mean_abs_shap']]
    ax.barh(
        [clean_label(f, 60) for f in who_shap_df['feature']],
        who_shap_df['mean_abs_shap'],
        color=colors, edgecolor='none', height=0.6
    )
    ax.set_xlabel('Mean |SHAP value| (contribution to severity prediction)')
    ax.set_title(
        'SHAP Importance of WHO 2009 Warning Signs\n'
        'XGBoost — Training cohort (Oct–Dec 2025)',
        fontsize=10
    )
    ax.axvline(who_shap.mean(), color='grey', linestyle='--', linewidth=0.8,
               label=f'Mean = {who_shap.mean():.4f}')
    ax.legend(fontsize=8)
    plt.tight_layout()
    who_path = OUT_FIGS / 'shap_who_bar.png'
    plt.savefig(who_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVE]  WHO SHAP bar → {who_path}")

print("\n" + "=" * 70)
print("04_shap.py  COMPLETE  —  Run 05_calibration_dca.py next")
print("=" * 70)
