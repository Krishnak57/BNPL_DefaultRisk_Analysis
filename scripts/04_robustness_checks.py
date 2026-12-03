"""Step 4 - Checks that try to break our own results.

Run AFTER 02_train_models.py:   python scripts/04_robustness_checks.py   (~6 minutes)

1. Shuffled-label test: train on randomly shuffled outcomes. A pipeline with a leak would
   still score well; an honest one should average about 0.5.
2. Duplicate overlap: rows that appear in both training and test data could inflate scores.
3. Five other random train/test splits: does the model ranking hold?
4. Logistic regression on the raw, uncleaned columns: how much does our cleaning matter?
5. Was dropping the "total past due" feature reasonable? (checked on training data only)

Output: results/robustness.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.data as D
from src.config import RESULTS, SVM_TRAIN_SIZE, TARGET
from src.data import FEATURES, build_features, load_raw
from src.models import MODEL_ORDER, build, scores


def main():
    best = {k: v["params"] for k, v in json.loads((RESULTS / "best_params.json").read_text()).items()}
    raw = load_raw()
    X, y = build_features(raw)
    sp = np.load(RESULTS / "split.npz")
    tr, te = sp["train"], sp["test"]
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    out = {}

    # 1. shuffled labels (repeat: one shuffle is one random draw)
    out["shuffled_labels"] = {}
    for m, reps in [("Logistic Regression", 20), ("Random Forest", 6)]:
        aucs = []
        for r in range(reps):
            ys = pd.Series(np.random.default_rng(r).permutation(ytr.values), index=ytr.index)
            aucs.append(roc_auc_score(yte, scores(build(m, FEATURES, **best[m]).fit(Xtr, ys), Xte)))
        out["shuffled_labels"][m] = {"mean": float(np.mean(aucs)), "min": float(np.min(aucs)), "max": float(np.max(aucs))}
        print(f"1. {m}: shuffled-label AUC mean {np.mean(aucs):.3f} (range {np.min(aucs):.3f}-{np.max(aucs):.3f})", flush=True)
    # Random forests with small leaves score BELOW 0.5 on shuffled labels (rare positives make
    # small-leaf averages skewed). Large leaves bring it back to ~0.5, which confirms the cause.
    a = []
    for r in range(3):
        ys = pd.Series(np.random.default_rng(r).permutation(ytr.values), index=ytr.index)
        p = build("Random Forest", FEATURES, max_depth=12, min_samples_leaf=2000, n_estimators=100).fit(Xtr, ys)
        a.append(roc_auc_score(yte, scores(p, Xte)))
    out["shuffled_labels"]["Random Forest (leaf 2000)"] = {"mean": float(np.mean(a))}
    print(f"   RF with large leaves (2000): shuffled-label AUC mean {np.mean(a):.3f}", flush=True)

    # 2. duplicates shared by train and test
    key = pd.util.hash_pandas_object(raw, index=False)
    dup = key.iloc[te].isin(set(key.iloc[tr])).values
    S = pd.read_csv(RESULTS / "test_scores.csv", index_col=0)
    out["duplicates"] = {"test_rows_matching_train": int(dup.sum()),
                         "rf_auc_all": roc_auc_score(S.y, S["Random Forest"]),
                         "rf_auc_without": roc_auc_score(S.y[~dup], S["Random Forest"][~dup])}
    print(f"2. {dup.sum()} test rows match a training row; RF AUC {out['duplicates']['rf_auc_all']:.4f} -> "
          f"{out['duplicates']['rf_auc_without']:.4f} without them", flush=True)

    # 3. five other random splits
    rows = []
    for seed in [1, 2, 3, 4, 5]:
        a_idx, b_idx = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
        Xa, Xb, ya, yb = X.iloc[a_idx], X.iloc[b_idx], y.iloc[a_idx], y.iloc[b_idx]
        s_idx, _ = train_test_split(np.arange(len(Xa)), train_size=SVM_TRAIN_SIZE, stratify=ya, random_state=seed)
        r = {"seed": seed}
        for m in MODEL_ORDER:
            Xf, yf = (Xa.iloc[s_idx], ya.iloc[s_idx]) if m == "SVM (RBF)" else (Xa, ya)
            r[m] = roc_auc_score(yb, scores(build(m, FEATURES, **best[m]).fit(Xf, yf), Xb))
        rows.append(r)
        print(f"3. split {seed}: " + ", ".join(f"{m.split()[0]} {r[m]:.4f}" for m in MODEL_ORDER), flush=True)
    R = pd.DataFrame(rows).set_index("seed")
    ranks = [tuple(R.loc[s].sort_values(ascending=False).index) for s in R.index]
    out["other_splits"] = {"mean": R.mean().to_dict(), "sd": R.std().to_dict(),
                           "same_ranking_every_split": len(set(ranks)) == 1, "ranking": list(ranks[0])}

    # 4. LR on raw columns, no cleaning
    rawX = raw.drop(columns=[TARGET])
    lr_raw = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=best["Logistic Regression"]["C"], class_weight="balanced", max_iter=3000))
    lr_raw.fit(rawX.iloc[tr], ytr)
    lr_clean = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=best["Logistic Regression"]["C"], class_weight="balanced", max_iter=3000))
    lr_clean.fit(Xtr, ytr)
    out["lr_raw_vs_clean"] = {"raw_columns": roc_auc_score(yte, lr_raw.predict_proba(rawX.iloc[te])[:, 1]),
                              "cleaned_no_log": roc_auc_score(yte, lr_clean.predict_proba(Xte)[:, 1])}
    print(f"4. LR raw columns AUC {out['lr_raw_vs_clean']['raw_columns']:.4f} vs cleaned "
          f"{out['lr_raw_vs_clean']['cleaned_no_log']:.4f}", flush=True)

    # 5. total past due (cross-validation on training data only)
    Xt2 = Xtr.copy()
    Xt2["total_past_due"] = Xtr[["late_30_59", "late_60_89", "late_90"]].sum(axis=1, min_count=3)
    D.SKEWED.append("total_past_due")
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    out["total_past_due_cv"] = {}
    for m in ["Logistic Regression", "Random Forest"]:
        a = cross_val_score(build(m, FEATURES, **best[m]), Xt2[FEATURES], ytr, cv=cv, scoring="roc_auc").mean()
        b = cross_val_score(build(m, FEATURES + ["total_past_due"], **best[m]), Xt2, ytr, cv=cv, scoring="roc_auc").mean()
        out["total_past_due_cv"][m] = {"without": a, "with": b}
        print(f"5. {m}: CV AUC without {a:.4f}, with total_past_due {b:.4f}", flush=True)

    (RESULTS / "robustness.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
