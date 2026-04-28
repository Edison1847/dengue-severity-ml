"""
02_models.py
Dengue Severity Classifier — V1

Trains four models on the temporal training set (Oct–Dec 2025, n≈112):
  Tier 1: XGBoost      — nested 5-fold CV (primary, TRIPOD+AI compliant)
  Tier 2: LightGBM     — stratified 5-fold CV
  Tier 2: Logistic Regression — stratified 5-fold CV (baseline comparator)
  Tier 2: Soft-voting Ensemble (LightGBM + LR)

Also trains a WHO-warning-signs-only XGBoost (for head-to-head comparison).

Saves trained final models (fitted on full training set) to outputs/models/.

Run AFTER 01_preprocessing.py.
Output: outputs/models/trained_models.pkl
"""

import pickle
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from sklearn.model_selection import (StratifiedKFold, RandomizedSearchCV,
                                      GridSearchCV, cross_val_predict)
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE       = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
OUT_MODELS = BASE / "outputs" / "models"
OUT_TABLES = BASE / "outputs" / "tables"

RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_ITER_SEARCH = 30   # RandomizedSearchCV iterations

print("=" * 70)
print("02_models.py  —  Dengue Severity Classifier V1")
print("=" * 70)

# ─── LOAD PREPROCESSED DATA ───────────────────────────────────────────────────
with open(OUT_MODELS / 'preprocessed.pkl', 'rb') as f:
    data = pickle.load(f)

X_train           = data['X_train']
y_train           = data['y_train']
X_train_who       = data['X_train_who']
X_train_who_count = data['X_train_who_count']
SPW               = data['scale_pos_weight']

print(f"\n[LOAD]  X_train: {X_train.shape}  |  y_train distribution: {y_train.value_counts().to_dict()}")
print(f"[LOAD]  X_train_who: {X_train_who.shape}")
print(f"[LOAD]  scale_pos_weight: {SPW}")

# ─── CV SETUP ────────────────────────────────────────────────────────────────
outer_cv = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
inner_cv = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

results = {}   # will store all CV metrics

# ══════════════════════════════════════════════════════════════════════════════
# TIER 1 — XGBOOST (Nested CV — primary TRIPOD+AI compliant validation)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("TIER 1 — XGBoost (nested 5-fold CV)")
print("─" * 50)

xgb_param_dist = {
    'n_estimators':     [100, 200, 300, 500],
    'max_depth':        [3, 4, 5, 6],
    'learning_rate':    [0.01, 0.05, 0.1],
    'subsample':        [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
    'min_child_weight': [1, 3, 5],
    'gamma':            [0, 0.1, 0.2],
}

xgb_fixed = dict(
    scale_pos_weight = SPW,
    eval_metric      = 'auc',
    random_state     = RANDOM_STATE,
    n_jobs           = -1,
    tree_method      = 'hist',
)

outer_aucs_xgb = []
outer_briers_xgb = []

for fold, (tr_idx, va_idx) in enumerate(outer_cv.split(X_train, y_train), 1):
    X_fold_tr, X_fold_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
    y_fold_tr, y_fold_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

    inner_search = RandomizedSearchCV(
        xgb.XGBClassifier(**xgb_fixed),
        param_distributions = xgb_param_dist,
        n_iter   = N_ITER_SEARCH,
        cv       = inner_cv,
        scoring  = 'roc_auc',
        random_state = RANDOM_STATE,
        n_jobs   = -1,
        verbose  = 0,
    )
    inner_search.fit(X_fold_tr, y_fold_tr)

    y_prob = inner_search.best_estimator_.predict_proba(X_fold_va)[:, 1]
    auc    = roc_auc_score(y_fold_va, y_prob)
    brier  = brier_score_loss(y_fold_va, y_prob)
    outer_aucs_xgb.append(auc)
    outer_briers_xgb.append(brier)
    print(f"  Fold {fold}: AUC={auc:.4f}  Brier={brier:.4f}  "
          f"Best params: n_est={inner_search.best_params_.get('n_estimators','?')}  "
          f"depth={inner_search.best_params_.get('max_depth','?')}")

results['xgb_cv_auc_mean']   = round(np.mean(outer_aucs_xgb), 4)
results['xgb_cv_auc_std']    = round(np.std(outer_aucs_xgb), 4)
results['xgb_cv_brier_mean'] = round(np.mean(outer_briers_xgb), 4)
results['xgb_cv_brier_std']  = round(np.std(outer_briers_xgb), 4)

print(f"\n  XGBoost nested CV AUC: {results['xgb_cv_auc_mean']:.4f} ± {results['xgb_cv_auc_std']:.4f}")
print(f"  XGBoost nested CV Brier: {results['xgb_cv_brier_mean']:.4f} ± {results['xgb_cv_brier_std']:.4f}")

# Final XGBoost — fit on full training set using RandomizedSearchCV
print("\n  Training final XGBoost on full training set...")
final_xgb_search = RandomizedSearchCV(
    xgb.XGBClassifier(**xgb_fixed),
    param_distributions = xgb_param_dist,
    n_iter   = N_ITER_SEARCH,
    cv       = inner_cv,
    scoring  = 'roc_auc',
    random_state = RANDOM_STATE,
    n_jobs   = -1,
    verbose  = 0,
)
final_xgb_search.fit(X_train, y_train)
xgb_final = final_xgb_search.best_estimator_
results['xgb_best_params'] = final_xgb_search.best_params_
print(f"  Final XGBoost best params: {final_xgb_search.best_params_}")

# ══════════════════════════════════════════════════════════════════════════════
# TIER 2 — LIGHTGBM (stratified 5-fold CV)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("TIER 2 — LightGBM (stratified 5-fold CV)")
print("─" * 50)

lgbm_param_dist = {
    'n_estimators':  [100, 200, 300],
    'num_leaves':    [15, 31, 63],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample':     [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
    'min_child_samples': [5, 10, 20],
}

lgbm_fixed = dict(
    class_weight = 'balanced',
    random_state = RANDOM_STATE,
    n_jobs       = -1,
    verbose      = -1,
)

lgbm_search = RandomizedSearchCV(
    lgb.LGBMClassifier(**lgbm_fixed),
    param_distributions = lgbm_param_dist,
    n_iter   = N_ITER_SEARCH,
    cv       = outer_cv,
    scoring  = 'roc_auc',
    random_state = RANDOM_STATE,
    n_jobs   = -1,
    verbose  = 0,
)
lgbm_search.fit(X_train, y_train)

# CV AUC from cross_val_predict for Brier
lgbm_cv_probs = cross_val_predict(
    lgbm_search.best_estimator_, X_train, y_train,
    cv=outer_cv, method='predict_proba', n_jobs=-1
)[:, 1]

results['lgbm_cv_auc_mean']   = round(roc_auc_score(y_train, lgbm_cv_probs), 4)
results['lgbm_cv_brier_mean'] = round(brier_score_loss(y_train, lgbm_cv_probs), 4)
results['lgbm_best_params']   = lgbm_search.best_params_

# Final LightGBM
lgbm_final = lgb.LGBMClassifier(**lgbm_fixed, **lgbm_search.best_params_)
lgbm_final.fit(X_train, y_train)

print(f"  LightGBM CV AUC: {results['lgbm_cv_auc_mean']:.4f}")
print(f"  LightGBM CV Brier: {results['lgbm_cv_brier_mean']:.4f}")
print(f"  Best params: {lgbm_search.best_params_}")

# ══════════════════════════════════════════════════════════════════════════════
# TIER 2 — LOGISTIC REGRESSION (baseline comparator)
# LR does not handle NaN — wrap in Pipeline with median imputer
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("TIER 2 — Logistic Regression (baseline comparator)")
print("─" * 50)

lr_param_grid = {
    'lr__C':       [0.001, 0.01, 0.1, 1, 10],
    'lr__penalty': ['l1', 'l2'],
}

lr_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('lr', LogisticRegression(solver='liblinear', class_weight='balanced',
                              max_iter=1000, random_state=RANDOM_STATE)),
])

lr_search = GridSearchCV(
    lr_pipe,
    param_grid = lr_param_grid,
    cv         = outer_cv,
    scoring    = 'roc_auc',
    n_jobs     = -1,
    verbose    = 0,
)
lr_search.fit(X_train, y_train)

lr_cv_probs = cross_val_predict(
    lr_search.best_estimator_, X_train, y_train,
    cv=outer_cv, method='predict_proba', n_jobs=-1
)[:, 1]

results['lr_cv_auc_mean']   = round(roc_auc_score(y_train, lr_cv_probs), 4)
results['lr_cv_brier_mean'] = round(brier_score_loss(y_train, lr_cv_probs), 4)
results['lr_best_params']   = lr_search.best_params_

# Final LR pipeline (imputer + LR with best params)
lr_final = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('lr', LogisticRegression(solver='liblinear', class_weight='balanced',
                              max_iter=1000, random_state=RANDOM_STATE,
                              C=lr_search.best_params_['lr__C'],
                              penalty=lr_search.best_params_['lr__penalty'])),
])
lr_final.fit(X_train, y_train)

print(f"  LR CV AUC: {results['lr_cv_auc_mean']:.4f}")
print(f"  LR CV Brier: {results['lr_cv_brier_mean']:.4f}")
print(f"  Best params: {lr_search.best_params_}")

# ══════════════════════════════════════════════════════════════════════════════
# TIER 2 — SOFT-VOTING ENSEMBLE (LightGBM + LR)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("TIER 2 — Soft-voting Ensemble (LightGBM + LR)")
print("─" * 50)

ensemble_final = VotingClassifier(
    estimators=[
        ('lgbm', lgb.LGBMClassifier(**lgbm_fixed, **lgbm_search.best_params_)),
        ('lr',   Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('lr', LogisticRegression(solver='liblinear', class_weight='balanced',
                                      max_iter=1000, random_state=RANDOM_STATE,
                                      C=lr_search.best_params_['lr__C'],
                                      penalty=lr_search.best_params_['lr__penalty'])),
        ])),
    ],
    voting='soft',
    n_jobs=-1,
)
ensemble_final.fit(X_train, y_train)

ensemble_cv_probs = cross_val_predict(
    ensemble_final, X_train, y_train,
    cv=outer_cv, method='predict_proba', n_jobs=-1
)[:, 1]

results['ensemble_cv_auc_mean']   = round(roc_auc_score(y_train, ensemble_cv_probs), 4)
results['ensemble_cv_brier_mean'] = round(brier_score_loss(y_train, ensemble_cv_probs), 4)

print(f"  Ensemble CV AUC: {results['ensemble_cv_auc_mean']:.4f}")
print(f"  Ensemble CV Brier: {results['ensemble_cv_brier_mean']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# WHO WARNING SIGNS — XGBoost trained on WHO-only features
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("WHO Warning Signs Model (head-to-head comparator)")
print("─" * 50)

who_search = RandomizedSearchCV(
    xgb.XGBClassifier(**xgb_fixed),
    param_distributions = xgb_param_dist,
    n_iter   = N_ITER_SEARCH,
    cv       = outer_cv,
    scoring  = 'roc_auc',
    random_state = RANDOM_STATE,
    n_jobs   = -1,
    verbose  = 0,
)
who_search.fit(X_train_who, y_train)

who_cv_probs = cross_val_predict(
    who_search.best_estimator_, X_train_who, y_train,
    cv=outer_cv, method='predict_proba', n_jobs=-1
)[:, 1]

results['who_cv_auc_mean']   = round(roc_auc_score(y_train, who_cv_probs), 4)
results['who_cv_brier_mean'] = round(brier_score_loss(y_train, who_cv_probs), 4)

xgb_who_final = who_search.best_estimator_

print(f"  WHO-only model CV AUC: {results['who_cv_auc_mean']:.4f}")
print(f"  WHO-only model CV Brier: {results['who_cv_brier_mean']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# COMPARATOR 2 — WHO WARNING SIGN COUNT  (logistic regression, single feature)
# Feature: sum of the 7 official binary WHO warning signs (0–7).
# This mirrors the published count-≥3 threshold comparator (AUC ≈ 0.74,
# Phuong et al. PLOS NTD 2014) while retaining a continuous probability score.
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─" * 50)
print("COMPARATOR 2 — WHO Warning Sign Count (LR, single feature)")
print("─" * 50)

who_count_lr = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ('lr', LogisticRegression(solver='liblinear', class_weight='balanced',
                              max_iter=1000, random_state=RANDOM_STATE, C=1.0)),
])

who_count_cv_probs = cross_val_predict(
    who_count_lr, X_train_who_count, y_train,
    cv=outer_cv, method='predict_proba', n_jobs=-1,
)[:, 1]

results['who_count_cv_auc_mean']   = round(roc_auc_score(y_train, who_count_cv_probs), 4)
results['who_count_cv_brier_mean'] = round(brier_score_loss(y_train, who_count_cv_probs), 4)

who_count_lr_final = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ('lr', LogisticRegression(solver='liblinear', class_weight='balanced',
                              max_iter=1000, random_state=RANDOM_STATE, C=1.0)),
])
who_count_lr_final.fit(X_train_who_count, y_train)

print(f"  WHO-count LR CV AUC   : {results['who_count_cv_auc_mean']:.4f}")
print(f"  WHO-count LR CV Brier : {results['who_count_cv_brier_mean']:.4f}")

# ─── SUMMARY TABLE ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("INTERNAL VALIDATION SUMMARY (Stratified 5-fold CV)")
print("=" * 60)
print(f"{'Model':<30} {'AUC (mean)':<14} {'AUC (SD)':<12} {'Brier'}")
print("-" * 60)
rows = [
    ('XGBoost (nested CV)',      results['xgb_cv_auc_mean'],           results['xgb_cv_auc_std'], results['xgb_cv_brier_mean']),
    ('LightGBM',                  results['lgbm_cv_auc_mean'],          '—',                       results['lgbm_cv_brier_mean']),
    ('Logistic Regression',       results['lr_cv_auc_mean'],            '—',                       results['lr_cv_brier_mean']),
    ('Ensemble (LGBM + LR)',      results['ensemble_cv_auc_mean'],      '—',                       results['ensemble_cv_brier_mean']),
    ('WHO-only (7 signs, XGB)',   results['who_cv_auc_mean'],           '—',                       results['who_cv_brier_mean']),
    ('WHO-count (LR, 1 feature)', results['who_count_cv_auc_mean'],     '—',                       results['who_count_cv_brier_mean']),
]
for name, auc, std, brier in rows:
    print(f"{name:<30} {str(auc):<14} {str(std):<12} {brier}")

# ─── SAVE ─────────────────────────────────────────────────────────────────────
save_dict = {
    'xgb_final':          xgb_final,
    'lgbm_final':         lgbm_final,
    'lr_final':           lr_final,
    'ensemble_final':     ensemble_final,
    'xgb_who_final':      xgb_who_final,
    'who_count_lr_final': who_count_lr_final,
    'cv_results':         results,
}

out_path = OUT_MODELS / 'trained_models.pkl'
with open(out_path, 'wb') as f:
    pickle.dump(save_dict, f, protocol=4)

# Save CV summary to CSV
cv_df = pd.DataFrame([
    {'Model': 'XGBoost (nested CV)', 'CV_AUC_mean': results['xgb_cv_auc_mean'],
     'CV_AUC_sd': results['xgb_cv_auc_std'], 'CV_Brier': results['xgb_cv_brier_mean']},
    {'Model': 'LightGBM', 'CV_AUC_mean': results['lgbm_cv_auc_mean'],
     'CV_AUC_sd': '—', 'CV_Brier': results['lgbm_cv_brier_mean']},
    {'Model': 'Logistic Regression', 'CV_AUC_mean': results['lr_cv_auc_mean'],
     'CV_AUC_sd': '—', 'CV_Brier': results['lr_cv_brier_mean']},
    {'Model': 'Ensemble (LGBM+LR)', 'CV_AUC_mean': results['ensemble_cv_auc_mean'],
     'CV_AUC_sd': '—', 'CV_Brier': results['ensemble_cv_brier_mean']},
    {'Model': 'WHO-only (7 signs, XGB)', 'CV_AUC_mean': results['who_cv_auc_mean'],
     'CV_AUC_sd': '—', 'CV_Brier': results['who_cv_brier_mean']},
    {'Model': 'WHO-count (LR)', 'CV_AUC_mean': results['who_count_cv_auc_mean'],
     'CV_AUC_sd': '—', 'CV_Brier': results['who_count_cv_brier_mean']},
])
cv_df.to_csv(OUT_TABLES / 'cv_results.csv', index=False)

print(f"\n[SAVE]  Trained models saved → {out_path}")
print(f"[SAVE]  CV results saved → outputs/tables/cv_results.csv")
print("\n" + "=" * 70)
print("02_models.py  COMPLETE  —  Run 03_validation.py next")
print("=" * 70)
