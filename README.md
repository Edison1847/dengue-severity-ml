# Dengue Severity Classifier — V1

**Machine learning-based prediction of dengue severity (DF without bleeding vs DF with bleeding / DHF / DSS) in hospitalised adults — Colombo South Teaching Hospital, Sri Lanka**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![TRIPOD+AI](https://img.shields.io/badge/Reporting-TRIPOD%2BAI%202024-orange)](https://www.tripod-statement.org)

---

## Overview

This repository contains the full analysis pipeline for a temporally validated machine learning study predicting dengue severity at hospital admission. XGBoost, LightGBM, Logistic Regression, and a soft-voting Ensemble are trained on admission-day clinical and laboratory features and validated prospectively across two epidemic seasons.

**Study design:** Temporal train-validate split (train: Oct–Dec 2025, n=113; validate: Jan–Apr 2026, n=123)  
**Outcome:** Binary — non-severe DF (n=75) vs severe DF-Bleeding / DHF / DSS (n=161)  
**Total N:** 236 adult inpatients  
**Reporting standard:** TRIPOD+AI 2024

---

## Key Results

| Model | CV AUC | Temporal AUC | Sensitivity | Specificity | Brier |
|-------|--------|--------------|-------------|-------------|-------|
| Ensemble (primary) | **0.720** | **0.802** (95%CI 0.72–0.89) | **80.7%** | **68.6%** | **0.165** |
| LightGBM | — | 0.812 (95%CI 0.73–0.89) | — | — | — |
| XGBoost | — | — | — | — | — |
| Logistic Regression | — | — | — | — | — |

**Day-of-illness stratified (Ensemble, day 4–6):** AUC 0.863 (95%CI 0.74–0.96), sensitivity 92.0%, specificity 70.0%

**Top SHAP predictors:** Haematocrit · Age · Pulse pressure · AST — *no WHO 2009 warning sign appeared in the top 10*

**Platelet count** — the conventional dengue monitoring priority — ranked **14th** in SHAP importance.

**WHO warning-sign floor effect (clinical observation):** At admission, 51.7% of patients had zero WHO 2009 warning signs and only 6.4% had three or more — a structural constraint on symptom-based triage independent of model performance.

---

## Repository Structure

```
├── scripts/
│   ├── 01_preprocessing.py       # Feature engineering, leakage audit, NZV filter, train/val split
│   ├── 02_models.py              # XGBoost, LightGBM, LR, Ensemble + WHO comparators
│   ├── 03_validation.py          # Temporal validation, DeLong tests, DOI-stratified AUC
│   ├── 04_shap.py                # SHAP explainability — beeswarm, waterfall, dependence plots
│   ├── 05_calibration_dca.py     # Calibration curves, Brier scores, Decision Curve Analysis
│   ├── 06_results_summary.py     # Master results table, abstract numbers
│   ├── 07_additional_analyses.py # NRI/IDI, WHO prevalence chart, SHAP dependence, thresholds
│   ├── generate_abstract_pdf.py  # Generates slma_abstract_v4.pdf (fpdf2)
│   └── utils.py                  # DeLong test, AUC CI, compute_metrics helpers
├── outputs/
│   ├── figures/                  # All plots (300 DPI PNG)
│   └── tables/                   # CSV result tables + slma_abstract_v4.pdf
└── README.md
```

> **Note:** Raw data (`data/`) and fitted model files (`outputs/models/*.pkl`) are excluded from this repository — they contain patient-level clinical data subject to institutional data governance.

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

Generate the SLMA abstract PDF:

```bash
python -X utf8 scripts/generate_abstract_pdf.py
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
fpdf2 >= 2.5
```

```bash
pip install xgboost lightgbm scikit-learn shap pandas numpy matplotlib scipy fpdf2
```

---

## Methods Summary

### Feature Engineering
- Admission-day clinical and laboratory features from structured CRF data; 498 candidate features reduced to 102 after near-zero variance (≥98% identical on training rows) and high-missingness (>80% on training rows) filters
- **Leakage audit:** Bleeding manifestation variables (section 14.12) excluded — 19/40 patients had bleeding onset documented after admission (retrospective form completion confirmed); directly overlaps with outcome definition
- Educational level excluded as a clinically indefensible sociodemographic proxy for a bedside tool
- WHO 2009 warning signs restricted to 7 official binary criteria; abdominal pain criterion timing-validated (onset ≤ USS day − 1 in severe cases); day-of-onset sub-fields dropped (85–100% missing)
- **Outcome:** DF-Bleeding, DHF, and DSS all mapped to severe (=1); DSS included from V1

### Models
- **XGBoost:** Nested 5-fold CV with RandomizedSearchCV hyperparameter tuning
- **LightGBM:** 5-fold CV with RandomizedSearchCV
- **Logistic Regression:** 5-fold CV with L2 regularisation
- **Ensemble (primary):** Soft-voting (LightGBM + Logistic Regression) — selected on best Brier score and Decision Curve net benefit

### Validation
- Temporal split preferred over random split to avoid optimistic performance inflation and to mirror prospective deployment
- DeLong test for AUC pair comparisons
- Day-of-illness stratified AUC (Day 1–3, 4–6, 7+)
- Calibration (Brier score, calibration curves)
- Decision Curve Analysis for clinical net benefit
- NRI / IDI computed for supplementary reporting

### Explainability
- SHAP TreeExplainer (XGBoost)
- Beeswarm plot (top 20 features)
- Dependence plots for top predictors (HCT, Age, AST)
- Waterfall plots for representative patient examples

---

## Key Clinical Findings

- **Age** — absent from current WHO severity algorithms — ranked as the second strongest predictor alongside haematocrit
- **Pulse pressure** emerged as a top-4 SHAP predictor; hepatic transaminases (AST, ALT) ranked ahead of platelet count
- **More than 1 in 4** severe patients arrived already in the leaking phase (USS evidence ≤ admission day), reinforcing that admission-day prediction must be fast and accurate
- **Platelet count** (the conventional severity monitoring priority) ranked 14th — below haematodynamic and hepatic markers
- Performance was consistent across two independent epidemic seasons (Oct–Dec 2025 and Jan–Apr 2026)

---

## Ethical Considerations

- Study conducted under institutional ethics approval, Colombo South Teaching Hospital, Sri Lanka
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
