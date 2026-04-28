# Dengue Severity Classifier — V1

**Machine learning-based prediction of dengue severity (DF without bleeding vs DF with bleeding / DHF) in hospitalised adults — Colombo South Teaching Hospital, Sri Lanka**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![TRIPOD+AI](https://img.shields.io/badge/Reporting-TRIPOD%2BAI%202024-orange)](https://www.tripod-statement.org)

---

## Overview

This repository contains the full analysis pipeline for a temporally validated machine learning study predicting dengue haemorrhagic fever severity at hospital admission. The study compares XGBoost, LightGBM, Logistic Regression, and a soft-voting Ensemble against WHO 2009 warning sign comparator models.

**Study design:** Temporal train-validate split (train: Oct–Dec 2025, n=112; validate: Jan–Apr 2026, n=121)  
**Outcome:** Binary — non-severe dengue fever (DF-NB) vs severe (DF-Bleeding / DHF)  
**Total working N:** 233 adult inpatients  
**Reporting standard:** TRIPOD+AI 2024

---

## Key Results

| Model | CV AUC | Temporal AUC | Sensitivity | Specificity |
|-------|--------|--------------|-------------|-------------|
| XGBoost | 0.605 ± 0.069 | **0.774** (95%CI 0.68–0.87) | 77.9% | 68.6% |
| LightGBM | 0.688 | 0.772 | — | — |
| Logistic Regression | 0.631 | — | — | — |
| Ensemble (LGBM+LR) | **0.703** | 0.772 | — | — |
| WHO warning signs only | — | 0.751 | — | — |
| WHO warning sign count | — | 0.757 | — | — |

**Top SHAP predictors (XGBoost):** Haematocrit, Age, AST, Abdominal pain, WBC, ALT — *no WHO warning sign appeared in the top 10*

**Novel finding:** 60% of patients had zero WHO 2009 warning signs at admission; only 2.7% had three or more — demonstrating a floor effect that limits WHO criteria utility in this adult inpatient cohort.

---

## Repository Structure

```
├── scripts/
│   ├── 01_preprocessing.py      # Feature engineering, leakage audit, train/val split
│   ├── 02_models.py             # XGBoost, LightGBM, LR, Ensemble + WHO comparators
│   ├── 03_validation.py         # Temporal validation, DeLong tests, DOI-stratified AUC
│   ├── 04_shap.py               # SHAP explainability — beeswarm, waterfall, WHO bar
│   ├── 05_calibration_dca.py    # Calibration curves, Brier scores, Decision Curve Analysis
│   ├── 06_results_summary.py    # Master results table, abstract numbers, abstract draft
│   ├── 07_additional_analyses.py# NRI/IDI, WHO prevalence chart, SHAP dependence, thresholds
│   └── utils.py                 # DeLong test, AUC CI, compute_metrics helpers
├── outputs/
│   ├── figures/                 # All plots (300 DPI PNG)
│   └── tables/                  # All CSV result tables + abstract text files
└── README.md
```

> **Note:** Raw data (`data/`) and fitted model files (`outputs/models/*.pkl`) are excluded from this repository as they contain patient-level clinical data subject to institutional data governance.

---

## Pipeline

Run scripts sequentially. All scripts require `python -X utf8` on Windows to handle Unicode output.

```bash
python -X utf8 scripts/01_preprocessing.py
python -X utf8 scripts/02_models.py
python -X utf8 scripts/03_validation.py
python -X utf8 scripts/04_shap.py
python -X utf8 scripts/05_calibration_dca.py
python -X utf8 scripts/06_results_summary.py
python -X utf8 scripts/07_additional_analyses.py
```

Or use the convenience runner:

```bash
python -X utf8 scripts/run_all.py
```

---

## Dependencies

```
python >= 3.9
xgboost >= 1.7
lightgbm >= 3.3
scikit-learn >= 1.2
shap >= 0.41
pandas >= 1.5
numpy >= 1.23
matplotlib >= 3.6
scipy >= 1.9
```

Install all dependencies:

```bash
pip install xgboost lightgbm scikit-learn shap pandas numpy matplotlib scipy
```

---

## Methods Summary

### Feature Engineering
- 496 admission-day clinical and laboratory features extracted from structured CRF data
- **Leakage audit:** Bleeding manifestation variables (section 14.12) excluded — 19/40 patients had bleeding onset documented after admission (retrospective form completion confirmed)
- Educational level excluded as clinically indefensible sociodemographic proxy
- WHO 2009 warning signs restricted to 7 official binary criteria; day-of-onset sub-fields dropped (85–100% missing)

### Models
- **XGBoost:** Nested 5-fold CV with RandomizedSearchCV hyperparameter tuning
- **LightGBM:** 5-fold CV with RandomizedSearchCV
- **Logistic Regression:** 5-fold CV with L2 regularisation
- **Ensemble:** Soft-voting (LightGBM + Logistic Regression)
- **WHO comparators:** XGBoost on 7 binary WHO features; Logistic Regression on WHO warning sign count (0–7)

### Validation
- Temporal split — models trained on one epidemic season, validated on the next
- DeLong test for all AUC pair comparisons
- Day-of-illness stratified AUC (Day 1–3, 4–6, 7+)
- Calibration (Brier score, calibration curves)
- Decision Curve Analysis for clinical utility
- NRI / IDI vs WHO-count comparator

### Explainability
- SHAP TreeExplainer on XGBoost
- Beeswarm plot (top 20 features)
- Dependence plots for top 3 predictors (HCT, Age, AST)
- Waterfall plots for 3 patient examples

---

## Ethical Considerations

- Study conducted under institutional ethics approval, CSTH Sri Lanka
- No patient identifiers are included in this repository
- Raw data available upon reasonable request subject to institutional data governance

---

## Citation

> [To be updated upon publication]
> Machine learning-based prediction of dengue severity among hospitalised adults: a temporally validated cohort study from Sri Lanka.
> SLMA 139th Anniversary International Medical Congress, 2026.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
