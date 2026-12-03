"""Metrics used throughout the project."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, precision_recall_curve)


def ks_statistic(y, s) -> float:
    """Kolmogorov-Smirnov: max gap between the score distributions of defaulters and
    non-defaulters. Standard in bank credit scoring (higher = better separation)."""
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr - fpr))


def best_f1_threshold(y, s) -> float:
    """Threshold that maximizes F1. Chosen on TRAINING (out-of-fold) scores only."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])])


def bootstrap_auc_ci(y, s, n=300, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def caught_in_top(y, s, share=0.15) -> float:
    """If the lender reviews the `share` of applicants with the highest risk scores,
    what fraction of all the people who later default are in that group?"""
    y, s = np.asarray(y), np.asarray(s)
    k = int(round(share * len(s)))
    top = np.argsort(-s, kind="mergesort")[:k]
    return float(y[top].sum() / y.sum())


def summarize(y, s, threshold) -> dict:
    # Random-forest scores have many exact ties, and parallel tree-averaging can change the
    # last floating-point digit between runs. A tiny tolerance stops tied borrowers from
    # flipping across the cutoff, so precision/recall are identical on every machine.
    pred = (s >= threshold - 1e-9).astype(int)
    lo, hi = bootstrap_auc_ci(y, s)
    return {
        "ROC_AUC": roc_auc_score(y, s), "AUC_CI_low": lo, "AUC_CI_high": hi,
        "PR_AUC": average_precision_score(y, s), "KS": ks_statistic(y, s),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
        "Flagged_share": pred.mean(), "Caught_top15": caught_in_top(y, s, 0.15),
    }


def paired_auc_diff(y, s_a, s_b, n=500, seed=1) -> dict:
    """Paired bootstrap of AUC(A) - AUC(B) on the SAME resampled borrowers.
    If the 95% interval excludes 0, the difference is unlikely to be luck."""
    rng = np.random.default_rng(seed)
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    d = np.array(d)
    return {"AUC_diff": roc_auc_score(y, s_a) - roc_auc_score(y, s_b),
            "CI_low": float(np.percentile(d, 2.5)), "CI_high": float(np.percentile(d, 97.5)),
            "share_of_resamples_A_better": float((d > 0).mean())}
