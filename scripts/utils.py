"""
utils.py
Dengue Severity Classifier — V1
Utility functions: DeLong test (fastDeLong) and Decision Curve Analysis (DCA).
Both implemented from first principles — no extra packages required.

References:
- DeLong: Sun X, Xu W (2014) IEEE Signal Processing Letters 21(11):1389-1393
- DCA:    Vickers AJ, Elkin EB (2006) Med Decis Making 26(6):565-574
"""

import numpy as np
from scipy import stats


# ══════════════════════════════════════════════════════════════════════════════
# DELONG TEST — fastDeLong algorithm (Sun & Xu, 2014)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_midrank(x):
    """Compute midranks for the DeLong algorithm."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _fastDeLong(predictions_sorted_transposed, label_1_count):
    """
    Core fastDeLong computation.
    predictions_sorted_transposed: shape (n_models, n_samples), sorted by descending label
    label_1_count: number of positive cases
    Returns: (aucs array, covariance matrix)
    """
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]

    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)

    for i in range(k):
        tx[i, :] = _compute_midrank(positive_examples[i])
        ty[i, :] = _compute_midrank(negative_examples[i])
        tz[i, :] = _compute_midrank(predictions_sorted_transposed[i])

    aucs = (tz[:, :m].sum(axis=1) - tx.sum(axis=1)) / (m * n)

    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1) if m > 1 else 0.0]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1) if n > 1 else 0.0]])

    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true, y_pred_a, y_pred_b):
    """
    DeLong test: compare AUC of two models on the same dataset.

    Parameters
    ----------
    y_true   : array-like, true binary labels (0/1)
    y_pred_a : array-like, predicted probabilities from model A
    y_pred_b : array-like, predicted probabilities from model B

    Returns
    -------
    z        : float, z-statistic (positive = A > B)
    p_value  : float, two-tailed p-value
    auc_a    : float, AUC of model A
    auc_b    : float, AUC of model B
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred_a = np.asarray(y_pred_a, dtype=float)
    y_pred_b = np.asarray(y_pred_b, dtype=float)

    # Sort so positives come first
    order = np.lexsort((-y_true,))
    label_1_count = int(y_true.sum())

    pst = np.vstack([y_pred_a[order], y_pred_b[order]])
    aucs, cov = _fastDeLong(pst, label_1_count)

    auc_diff = aucs[0] - aucs[1]
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]

    if var_diff <= 0:
        return 0.0, 1.0, aucs[0], aucs[1]

    z = auc_diff / np.sqrt(var_diff)
    p_value = float(2 * stats.norm.cdf(-abs(z)))
    return float(z), p_value, float(aucs[0]), float(aucs[1])


def delong_auc_ci(y_true, y_pred, alpha=0.05):
    """
    Compute AUC with 95% CI using DeLong variance.

    Returns: (auc, ci_lower, ci_upper)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    order = np.lexsort((-y_true,))
    label_1_count = int(y_true.sum())

    pst = np.vstack([y_pred[order]])
    aucs, cov = _fastDeLong(pst, label_1_count)

    auc = float(aucs[0])
    se = float(np.sqrt(cov[0, 0]))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lower = max(0.0, auc - z_crit * se)
    ci_upper = min(1.0, auc + z_crit * se)
    return auc, ci_lower, ci_upper


# ══════════════════════════════════════════════════════════════════════════════
# DECISION CURVE ANALYSIS — Vickers & Elkin (2006)
# ══════════════════════════════════════════════════════════════════════════════

def decision_curve_analysis(y_true, model_predictions, thresholds=None):
    """
    Decision Curve Analysis (DCA).

    Net benefit at threshold pt:
        NB = (TP / n) - (FP / n) * pt / (1 - pt)

    Parameters
    ----------
    y_true            : array-like, true binary labels
    model_predictions : dict {model_name: y_pred_prob_array}
    thresholds        : array of probability thresholds (default 0.01–0.99 step 0.01)

    Returns
    -------
    dict with keys:
        'threshold'    : threshold array
        'Treat All'    : net benefit if everyone treated
        'Treat None'   : 0 everywhere
        model_name     : net benefit array for each model
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    y_true = np.asarray(y_true, dtype=float)
    n = len(y_true)
    n_pos = y_true.sum()
    n_neg = n - n_pos

    results = {'threshold': thresholds}

    # Treat-all
    treat_all_nb = []
    for pt in thresholds:
        nb = (n_pos / n) - (n_neg / n) * (pt / (1.0 - pt))
        treat_all_nb.append(nb)
    results['Treat All'] = np.array(treat_all_nb)

    # Treat-none: NB = 0 always
    results['Treat None'] = np.zeros(len(thresholds))

    # Each model
    for name, y_pred in model_predictions.items():
        y_pred = np.asarray(y_pred, dtype=float)
        nb_list = []
        for pt in thresholds:
            pos_mask = y_pred >= pt
            tp = float(((pos_mask) & (y_true == 1)).sum())
            fp = float(((pos_mask) & (y_true == 0)).sum())
            nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
            nb_list.append(nb)
        results[name] = np.array(nb_list)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# PERFORMANCE METRICS HELPER
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred_prob, threshold=0.5):
    """
    Compute full set of classification metrics at a given threshold.

    Returns dict: auc, sensitivity, specificity, ppv, npv, brier,
                  f1, balanced_accuracy, auc_ci_lower, auc_ci_upper
    """
    from sklearn.metrics import (roc_auc_score, brier_score_loss,
                                  f1_score, balanced_accuracy_score,
                                  confusion_matrix)

    y_true = np.asarray(y_true, dtype=float)
    y_pred_prob = np.asarray(y_pred_prob, dtype=float)
    y_pred_label = (y_pred_prob >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_pred_prob)
    auc_val, ci_lo, ci_hi = delong_auc_ci(y_true, y_pred_prob)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_label).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    brier = brier_score_loss(y_true, y_pred_prob)
    f1 = f1_score(y_true, y_pred_label, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred_label)

    return {
        'auc': round(auc, 4),
        'auc_ci_lower': round(ci_lo, 4),
        'auc_ci_upper': round(ci_hi, 4),
        'sensitivity': round(sensitivity, 4),
        'specificity': round(specificity, 4),
        'ppv': round(ppv, 4),
        'npv': round(npv, 4),
        'brier': round(brier, 4),
        'f1': round(f1, 4),
        'balanced_accuracy': round(bal_acc, 4),
    }
