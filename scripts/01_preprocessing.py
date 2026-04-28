"""
01_preprocessing.py
Dengue Severity Classifier — V1
CSTH Sri Lanka | N=228 patients | 323 variables

Loads raw Excel data, drops all forbidden/leakage columns, creates binary
outcome and temporal split labels, encodes categoricals, and saves the
processed feature matrices ready for model training.

Run this script FIRST before any other script.
Output: outputs/models/preprocessed.pkl
"""

import pandas as pd
import numpy as np
import pickle
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE = Path(r"D:\Projects\Dengue_Research\AI-Models\DF_NoBleedinf_vs_Bleeding\V1")
DATA_FILE   = BASE / "data"    / "CSTH Dengue Multi-variable Study (Responses).xlsx"
OUT_MODELS  = BASE / "outputs" / "models"
OUT_TABLES  = BASE / "outputs" / "tables"
OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("01_preprocessing.py  —  Dengue Severity Classifier V1")
print("=" * 70)

# ─── 1. LOAD ─────────────────────────────────────────────────────────────────
df = pd.read_excel(DATA_FILE)
print(f"\n[LOAD]  Raw shape: {df.shape[0]} rows × {df.shape[1]} columns")

# Strip all column names — handles trailing/leading whitespace from Google Forms
df.columns = df.columns.str.strip()
print(f"[LOAD]  Columns after strip: {df.shape[1]}")

# Drop fully unnamed/empty columns (cols 298–322 confirmed empty)
unnamed = [c for c in df.columns if str(c).startswith('Unnamed')]
df.drop(columns=unnamed, inplace=True)
print(f"[LOAD]  After dropping {len(unnamed)} unnamed cols: {df.shape[1]} columns")

# ─── 2. PRESERVE CRITICAL COLUMNS BEFORE DROPPING ───────────────────────────
OUTCOME_COL = '31. Final diagnosis according to Dengue classification'
DATE_COL    = 'III. Date of admission:'
DOI_COL     = '13. The day of the illness at which the patient was admitted to the hospital (days)'

for col in [OUTCOME_COL, DATE_COL, DOI_COL]:
    if col not in df.columns:
        # Try to find closest match
        matches = [c for c in df.columns if col[:20] in c]
        print(f"  WARNING: '{col}' not found. Closest: {matches[:3]}")

raw_outcome  = df[OUTCOME_COL].copy()
raw_date     = pd.to_datetime(df[DATE_COL], dayfirst=True, errors='coerce')
raw_doi      = pd.to_numeric(df[DOI_COL], errors='coerce')

# ─── 3. BUILD FORBIDDEN COLUMN LISTS ────────────────────────────────────────

# 3A — Admin / identifiers (drop entirely — date used above, then dropped)
cols_admin = [
    'Timestamp',
    'I. Patient ID:',
    'II. Phone number:',
    'III. Date of admission:',
    'IV. Date of discharge:',
    '12. Date of symptom onset:',
    'Response Edit URL',
    '33.1. Please mention additional comments, if there are any.',
    '4.  Educational level:',   # sociodemographic proxy — not a clinical predictor;
                                # top SHAP rank 6 but indefensible in clinical ML model
]

# 3B — Post-admission lab values (data leakage — occur DURING hospital stay)
cols_leakage_labs = [
    '19.1.2. Lowest:',
    '19.1.2.1. Day of the illness:',
    '19.1.3. On discharge:',
    '19.3.2. Lowest:',
    '19.3.2.1. Day of the illness:',
    '19.3.3. Highest:',
    '19.3.3.1. Day of the illness:',
    '19.3.4. On discharge:',
    '19.4.2. Highest:',
    '19.4.2.1. Day of the illness:',
    '19.4.3. On discharge:',
    '19.5.2. Highest:',
    '19.5.2.1. Day of the illness:',
    '19.5.3. On discharge:',
    # Creatinine — conditional baseline (only recorded if renal derangement during admission = leakage signal)
    '19.6.2. If the creatinine level is deranged during admission; If available, most recent baseline creatinine level during last 3 months',
    '19.6.3. Highest, if the patient has renal involvement',
    '19.6.4. If the patient has developed AKI and on recovery, the best improved creatinine',
    '19.10.2. Highest:',
    '19.10.2.1. Day of the illness:',
    '19.10.3. On discharge:',
]

# 3C — Blood culture (results take 24-48h minimum — not available at admission)
cols_blood_culture = [
    '19.9. Blood culture:',
    '19.9.1. If positive, organism/s isolated:',
]

# 3D — Primary outcome and secondary outcomes (never use as features)
cols_outcomes = [
    '31. Final diagnosis according to Dengue classification',
    '32. Outcome at discharge',
    '32.3.1. If recovered with sequelae, specify the residual condition/s:',
    '32.4.1.1. Date of death',
    '32.4.1.2. Cause of death',
    '24. Need for ICU admission:',
    '25. Need for HDU admission',
    '30. Complications during hospital stay [Severe bleeding - Requiring blood transfusion]',
    '30. Complications during hospital stay [Multi-organ dysfunction]',
    '30. Complications during hospital stay [ARDS]',
    '30. Complications during hospital stay [Acute Liver Failure]',
    '30. Complications during hospital stay [Acute Kidney Injury]',
    '30. Complications during hospital stay [Myocarditis]',
    '30. Complications during hospital stay [Fluid overload]',
    '30. Complications during hospital stay [Other:]',
    '30.8.1. If other, please specify:',
]

# 3E — LOS and HDU/ICU duration (post-admission outcomes)
cols_los_icu = [
    '27. Total duration of hospital stay (days):',
    '26. Number of days in the Non-ICU/HDU ward:',
    '24.1.1. If yes, from which day of the illness:',
    '24.1.2. If yes, the duration:',
    '25.1.1. If yes, from which day of the illness:',
    '25.1.2. If yes, the duration:',
]

# 3F — IV fluid intervention at admission (circular — reflects doctor's severity assessment)
cols_iv_admission = [
    '28.1.1. Were IV fluids used for resuscitation on admission?',
    '28.1.1.1. If yes, type of IV fluid',
    '28.1.1.2. How was it administered?',
    "28.1.1.2.1.1. If an infusion, what's the amount?",
    "28.1.1.2.2.1. If a bolus, what's the amount?",
    '28.1.1.3. Total Volume of crystalloids administered during the first hour of admission (ml)',
]

# 3G — Fluid bolus on admission (intervention, not patient biology)
cols_bolus = [
    '19.2.5. Was a fluid bolus given on admission?',
    '19.2.5.1.1. If yes, PCV after fluid bolus',
    '19.2.5.1.2. If yes, HCT after fluid bolus',
    '19.2.6. Inference after the first bolus:',
]

# 3H — During-admission vitals (serial measurements — leakage; only at-admission values kept)
cols_during_vitals = [
    '16.1.2. Highest;',                      # Highest temp during admission
    '16.1.2.1. Day of the illness:',          # Day of highest temp
    '16.2.3.1. Lowest BP - SBP',             # Lowest SBP during admission
    '16.2.3.2. Lowest BP - DBP',             # Lowest DBP during admission
    '16.2.3.3. PP (at lowest BP)',           # PP at lowest BP
    '16.2.3.4. PR',                          # PR at lowest BP (NOT admission PR 16.2.1.4)
    '16.2.3.5. Day of illness',              # Day of lowest BP
    '16.3.2. Lowest',                        # Lowest SpO2 during admission
    '16.3.2.1. Day of illness',              # Day of lowest SpO2
    '16.4.2. Highest',                       # Highest RR during admission
    '16.4.2.1. Day of illness',              # Day of highest RR
]

# 3I — Other interventions
cols_other_interventions = [
    'Did the patient go to critical phase?',
    '29. Antibiotics given?',
]

# Compile exact-match list
all_exact_forbidden = (
    cols_admin + cols_leakage_labs + cols_blood_culture +
    cols_outcomes + cols_los_icu + cols_iv_admission +
    cols_bolus + cols_during_vitals + cols_other_interventions
)

# 3J — Pattern-based drops (groups too large to list individually)
# Critical phase interventions: 28.2.x through 28.7.x
# NL ratio: 19.3.5.x
# USS (primary model): 20.1.x, 20.2
def pattern_forbidden(columns):
    """Return set of columns matching forbidden patterns."""
    drop = set()
    patterns_startswith = [
        '28.2.', '28.3.', '28.4.', '28.5.', '28.6.', '28.7.',  # critical phase
        '27.4.',        # blood products (nested under 27 in form)
        '19.3.5.',      # NL ratio (timing unresolved — excluded per decision)
        '20.1.',        # USS free fluid findings
        '14.12.',       # bleeding manifestations — form filled at discharge (retrospective);
                        # 19/40 patients had bleeding onset AFTER admission day (confirmed
                        # leakage check 2026-04-28). Parent q + all sub-questions excluded.
    ]
    patterns_exact = ['20.2. Day of the illness:']  # USS day of USS
    for col in columns:
        for p in patterns_startswith:
            if col.startswith(p):
                drop.add(col)
        for p in patterns_exact:
            if col == p:
                drop.add(col)
    return drop

pattern_drop = pattern_forbidden(df.columns.tolist())

# Merge all forbidden (exact match only if column exists)
exact_drop = set(c for c in all_exact_forbidden if c in df.columns)
missing_exact = set(c for c in all_exact_forbidden if c not in df.columns)

all_to_drop = exact_drop | pattern_drop
df.drop(columns=list(all_to_drop), inplace=True)

print(f"\n[DROP]  Exact forbidden found and dropped:   {len(exact_drop)}")
print(f"[DROP]  Pattern-based dropped:               {len(pattern_drop)}")
print(f"[DROP]  Total dropped:                       {len(all_to_drop)}")
print(f"[DROP]  Remaining columns:                   {df.shape[1]}")

if missing_exact:
    print(f"\n[WARN]  {len(missing_exact)} forbidden cols NOT found in data (check names):")
    for c in sorted(missing_exact):
        print(f"         · {c}")

# ─── 4. CREATE TEMPORAL SPLIT LABEL ─────────────────────────────────────────
# Train: Oct–Dec 2025 (n≈112) | Validate: Jan–Apr 2026 (n≈114)
df['temporal_split'] = (raw_date >= '2026-01-01').astype(int)
print(f"\n[SPLIT]  Train (temporal=0): {(df['temporal_split']==0).sum()}")
print(f"[SPLIT]  Validate (temporal=1): {(df['temporal_split']==1).sum()}")

# ─── 5. CREATE BINARY OUTCOME ────────────────────────────────────────────────
outcome_map = {
    'Dengue Fever without bleeding':                0,
    'Dengue Fever with bleeding':                   1,
    'Dengue Haemorrhagic Fever without shock':      1,
    'Dengue Haemorrhagic Fever with shock (DSS)': np.nan,  # descriptive only
}
df['outcome_binary'] = raw_outcome.map(outcome_map)

print(f"\n[OUTCOME]  Distribution:")
print(raw_outcome.value_counts(dropna=False).to_string())
print(f"\n[OUTCOME]  Binary outcome:")
print(df['outcome_binary'].value_counts(dropna=False).to_string())
print(f"[OUTCOME]  Working ML N (excluding DSS + missing): "
      f"{df['outcome_binary'].notna().sum()}")

# ─── 6. ADD DAY-OF-ILLNESS TO DATAFRAME (for validation stratification) ──────
df['doi_at_admission'] = raw_doi

# ─── 7. ML MASK — EXCLUDE DSS AND MISSING OUTCOME ───────────────────────────
ml_mask = df['outcome_binary'].notna()
df_ml = df[ml_mask].copy().reset_index(drop=True)
print(f"\n[ML]  Dataset after excluding DSS/missing: {df_ml.shape[0]} patients")

# ─── 8. SEPARATE FEATURES / METADATA ─────────────────────────────────────────
meta_cols = ['outcome_binary', 'temporal_split', 'doi_at_admission']
feature_cols = [c for c in df_ml.columns if c not in meta_cols]
print(f"[ML]  Feature columns before encoding: {len(feature_cols)}")

X_raw = df_ml[feature_cols].copy()
y     = df_ml['outcome_binary'].astype(int)
temporal = df_ml['temporal_split']
doi      = df_ml['doi_at_admission']

# ─── 9. IDENTIFY WHO WARNING SIGN COLUMNS (before encoding) ──────────────────
# Section 15 (warning signs) + Section 17 (danger signs)
who_raw_cols = [c for c in X_raw.columns
                if c.startswith('15.') or c.startswith('17.')]
print(f"[WHO]  Warning sign feature cols (pre-encoding): {len(who_raw_cols)}")

# ─── 10. ENCODE CATEGORICALS ─────────────────────────────────────────────────
# Force Yes/No-style columns to numeric 0/1 where possible
binary_map = {'Yes': 1, 'No': 0, 'yes': 1, 'no': 0,
              'Positive': 1, 'Negative': 0,
              'Male': 1, 'Female': 0,
              'Present': 1, 'Absent': 0}

for col in X_raw.select_dtypes(include='object').columns:
    mapped = X_raw[col].map(binary_map)
    if mapped.notna().sum() / X_raw[col].notna().sum() >= 0.85:
        X_raw[col] = mapped

# One-hot encode remaining object/category columns
cat_cols = X_raw.select_dtypes(include=['object', 'category']).columns.tolist()
print(f"[ENCODE]  Columns needing one-hot encoding: {len(cat_cols)}")

X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True, dummy_na=False)

# Convert all booleans to int
bool_cols = X_encoded.select_dtypes(include='bool').columns
X_encoded[bool_cols] = X_encoded[bool_cols].astype(int)

# Convert all remaining to numeric where possible
for col in X_encoded.columns:
    try:
        X_encoded[col] = pd.to_numeric(X_encoded[col], errors='raise')
    except (ValueError, TypeError):
        pass  # leave non-convertible columns as-is

print(f"[ENCODE]  Features after encoding: {X_encoded.shape[1]}")

# ─── SANITIZE COLUMN NAMES ────────────────────────────────────────────────────
# XGBoost forbids [, ], <   |   LightGBM forbids all special JSON characters
# Strategy: replace every non-alphanumeric char with underscore, deduplicate
def sanitize_cols(df):
    used = set()
    new_cols = []
    for col in df.columns:
        clean = re.sub(r'[^a-zA-Z0-9]', '_', col)
        clean = re.sub(r'_+', '_', clean).strip('_')
        if not clean:
            clean = 'col'
        # Guarantee uniqueness with a counter suffix
        candidate = clean
        counter = 1
        while candidate in used:
            candidate = f"{clean}_{counter}"
            counter += 1
        used.add(candidate)
        new_cols.append(candidate)
    df.columns = new_cols
    return df

X_encoded = sanitize_cols(X_encoded)
print(f"[ENCODE]  Column names sanitized (all special chars -> underscore)")

# ─── 11. WHO-ONLY FEATURE MATRIX ─────────────────────────────────────────────
# Official WHO 2009 warning signs — 7 binary presence/absence columns only.
# Day-of-onset sub-fields (85–100% missing) are excluded: they are a form
# artifact, not part of WHO 2009 clinical classification.
# Reference: WHO 2009 dengue guidelines;
#            Phuong et al. PLOS NTD 2014 doi:10.1371/journal.pntd.0002023
WHO_7_OFFICIAL = [
    '15_3_Persistent_vomiting',
    '15_4_Lethargy_restlessness',
    '15_5_Abdominal_pain_tenderness',
    '17_1_1_Clinically_detected_fluid_accumulation',
    '17_2_Mucosal_bleeding',
    '17_3_Liver_enlargement_2_cm',
    '17_4_Rapid_rise_in_PCV_haematocrit_with_falling_platelet_count',
]
who_encoded_cols = [c for c in X_encoded.columns if c in WHO_7_OFFICIAL]
print(f"[WHO]  Official WHO 2009 binary warning sign features: {len(who_encoded_cols)}/7")
if len(who_encoded_cols) < 7:
    print(f"[WHO]  WARN — missing cols: {[c for c in WHO_7_OFFICIAL if c not in X_encoded.columns]}")
X_who = X_encoded[who_encoded_cols].copy()

# WHO warning sign COUNT (0–7) — second comparator model
# NaN → 0: a sign not documented at admission is treated as absent.
# Published benchmark: count ≥3 achieves AUC ≈ 0.74 (Phuong et al. PLOS NTD 2014)
X_who_count = X_who.fillna(0).sum(axis=1).to_frame(name='who_warning_count')

# ─── 12. TRAIN / VALIDATE SPLIT ──────────────────────────────────────────────
train_mask = (temporal == 0).values
val_mask   = (temporal == 1).values

X_train     = X_encoded[train_mask].reset_index(drop=True)
X_val       = X_encoded[val_mask].reset_index(drop=True)
y_train     = y[train_mask].reset_index(drop=True)
y_val       = y[val_mask].reset_index(drop=True)
X_train_who       = X_who[train_mask].reset_index(drop=True)
X_val_who         = X_who[val_mask].reset_index(drop=True)
X_train_who_count = X_who_count[train_mask].reset_index(drop=True)
X_val_who_count   = X_who_count[val_mask].reset_index(drop=True)
doi_train         = doi[train_mask].reset_index(drop=True)
doi_val           = doi[val_mask].reset_index(drop=True)

print(f"\n[SPLIT]  X_train: {X_train.shape}  |  y_train: {y_train.value_counts().to_dict()}")
print(f"[SPLIT]  X_val:   {X_val.shape}  |  y_val:   {y_val.value_counts().to_dict()}")
print(f"[WHO]    X_train_who (7 features): {X_train_who.shape}")
print(f"[WHO]    Count distribution in train: {X_train_who_count['who_warning_count'].value_counts().sort_index().to_dict()}")

# Class imbalance check
n_pos = y_train.sum()
n_neg = len(y_train) - n_pos
spw = round(n_neg / n_pos, 4)
print(f"\n[CLASS]  Train — Severe: {n_pos}, Non-severe: {n_neg}")
print(f"[CLASS]  scale_pos_weight for XGBoost: {spw}")

# ─── 13. MISSING DATA REPORT ─────────────────────────────────────────────────
miss_pct = X_train.isnull().mean().sort_values(ascending=False)
high_miss = miss_pct[miss_pct > 0.05]
print(f"\n[MISSING]  Features with >5% missing in training set: {len(high_miss)}")
if len(high_miss) > 0:
    print(high_miss.head(10).to_string())

overall_miss = X_train.isnull().mean().mean()
print(f"[MISSING]  Mean missingness across all features: {overall_miss:.4f}")

# ─── 14. SAVE ─────────────────────────────────────────────────────────────────
save_dict = {
    'X_train':            X_train,
    'X_val':              X_val,
    'y_train':            y_train,
    'y_val':              y_val,
    'X_train_who':        X_train_who,
    'X_val_who':          X_val_who,
    'X_train_who_count':  X_train_who_count,
    'X_val_who_count':    X_val_who_count,
    'doi_train':          doi_train,
    'doi_val':            doi_val,
    'feature_names':      list(X_train.columns),
    'who_feature_names':  list(X_train_who.columns),
    'n_train':            len(y_train),
    'n_val':              len(y_val),
    'scale_pos_weight':   spw,
}

out_path = OUT_MODELS / 'preprocessed.pkl'
with open(out_path, 'wb') as f:
    pickle.dump(save_dict, f, protocol=4)

print(f"\n[SAVE]  Preprocessed data saved -> {out_path}")

# ─── 15. FEATURE LIST TO CSV ──────────────────────────────────────────────────
feat_df = pd.DataFrame({
    'feature': X_train.columns,
    'who_warning_sign': [c in who_encoded_cols for c in X_train.columns],
    'missing_pct_train': [round(X_train[c].isnull().mean(), 4) for c in X_train.columns],
    'dtype': [str(X_train[c].dtype) if X_train[c].ndim == 1
              else 'duplicate_col' for c in X_train.columns],
})
feat_df.to_csv(OUT_TABLES / 'feature_list.csv', index=False)
print(f"[SAVE]  Feature list saved -> outputs/tables/feature_list.csv")

print("\n" + "=" * 70)
print("01_preprocessing.py  COMPLETE")
print(f"  Total features: {X_train.shape[1]}")
print(f"  Train N={len(y_train)} | Validate N={len(y_val)}")
print(f"  Run 02_models.py next")
print("=" * 70)
