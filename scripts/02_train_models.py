"""Step 2 - Train, tune and compare the four course models (+ one industry benchmark).

Run from the project root:  python scripts/02_train_models.py

Outputs
  results/model_comparison.csv      test-set metrics for every model
  results/best_params.json          tuned hyper-parameters + CV AUC
  results/test_scores.csv           per-borrower test scores (used by later scripts)
  results/thin_file_auc.csv         AUC on thin-file vs. established borrowers
  results/risk_bands.csv            default rate by risk band for the chosen model
  results/feature_importance.csv    permutation importance (RF and LR)
  results/auc_differences.csv       paired bootstrap test: is model A really better than model B?
  results/split.npz                 train/test row indices (so every script uses the same split)
  figures/roc_pr_curves.png, figures/feature_importance.png
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (CV_FOLDS, FIGURES, RANDOM_STATE, RESULTS, SVM_TRAIN_SIZE, TEST_SIZE)
from src.data import FEATURES, build_features, load_raw, thin_file_mask
from src.evaluate import best_f1_threshold, paired_auc_diff, summarize
from src.models import MODEL_ORDER, PARAM_GRIDS, build, scores
from src.plotting import COLORS, SHORT, apply_style

apply_style()


def main():
    X, y = build_features(load_raw())
    idx = np.arange(len(X))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    np.savez(RESULTS / "split.npz", train=tr_idx, test=te_idx)
    Xtr, Xte, ytr, yte = X.iloc[tr_idx], X.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
    print(f"Train {len(Xtr):,} rows ({ytr.mean():.2%} default) | Test {len(Xte):,} rows ({yte.mean():.2%} default)")

    # Stratified subsample for the kernel SVM (see config.SVM_TRAIN_SIZE)
    svm_idx, _ = train_test_split(np.arange(len(Xtr)), train_size=SVM_TRAIN_SIZE,
                                  stratify=ytr, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, best, test_scores, fitted = [], {}, {}, {}

    for name in MODEL_ORDER:
        Xfit, yfit = (Xtr.iloc[svm_idx], ytr.iloc[svm_idx]) if name == "SVM (RBF)" else (Xtr, ytr)
        print(f"\n== {name}: tuning on {len(Xfit):,} rows ...", flush=True)
        t0 = time.time()
        gs = GridSearchCV(build(name, FEATURES), PARAM_GRIDS[name], scoring="roc_auc", cv=cv,
                          n_jobs=1 if name in ("Random Forest",) else -1, refit=False)
        gs.fit(Xfit, yfit)
        params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        print(f"   best {params}  CV AUC={gs.best_score_:.4f}  ({time.time() - t0:.0f}s)")

        # Out-of-fold training scores -> pick the decision threshold WITHOUT touching test data
        method = "decision_function" if name == "SVM (RBF)" else "predict_proba"
        oof = cross_val_predict(build(name, FEATURES, **params), Xfit, yfit, cv=cv, method=method)
        oof = oof[:, 1] if oof.ndim == 2 else oof
        thr = best_f1_threshold(yfit, oof)

        t0 = time.time()
        pipe = build(name, FEATURES, **params).fit(Xfit, yfit)
        fit_s = time.time() - t0
        s = scores(pipe, Xte)
        m = summarize(yte.values, s, thr)
        m.update({"Model": name, "Train_rows": len(Xfit), "Fit_seconds": round(fit_s, 1),
                  "CV_AUC": gs.best_score_, "Threshold": thr})
        rows.append(m)
        best[name] = {"params": params, "cv_auc": gs.best_score_, "threshold": thr}
        test_scores[name] = s
        fitted[name] = pipe
        print(f"   TEST  AUC={m['ROC_AUC']:.4f} [{m['AUC_CI_low']:.4f}, {m['AUC_CI_high']:.4f}]  "
              f"PR-AUC={m['PR_AUC']:.4f}  KS={m['KS']:.3f}  P={m['Precision']:.3f} R={m['Recall']:.3f} "
              f"F1={m['F1']:.3f}", flush=True)

    table = pd.DataFrame(rows).set_index("Model")
    table.to_csv(RESULTS / "model_comparison.csv", float_format="%.4f")
    (RESULTS / "best_params.json").write_text(json.dumps(best, indent=2, default=str))
    sc = pd.DataFrame(test_scores, index=Xte.index)
    sc["y"] = yte.values
    sc.to_csv(RESULTS / "test_scores.csv")
    joblib.dump(fitted, RESULTS / "fitted_models.joblib", compress=3)

    # ---------- thin-file vs established borrowers (test set) ----------
    thin = thin_file_mask(Xte).values
    tf_rows = []
    for name in MODEL_ORDER:
        s = test_scores[name]
        tf_rows.append({"Model": name,
                        "AUC_thin_file": roc_auc_score(yte[thin], s[thin]),
                        "AUC_established": roc_auc_score(yte[~thin], s[~thin])})
    tf = pd.DataFrame(tf_rows).set_index("Model")
    tf.loc["_counts", "AUC_thin_file"] = thin.sum()
    tf.loc["_counts", "AUC_established"] = (~thin).sum()
    tf.loc["_default_rate", "AUC_thin_file"] = yte[thin].mean()
    tf.loc["_default_rate", "AUC_established"] = yte[~thin].mean()
    tf.to_csv(RESULTS / "thin_file_auc.csv", float_format="%.4f")
    print("\nThin-file vs established (test):\n", tf.round(4))

    # ---------- are the AUC gaps real? paired bootstrap on the same test borrowers ----------
    pairs = [("Random Forest", "Logistic Regression"), ("Random Forest", "Decision Tree"),
             ("Random Forest", "SVM (RBF)"), ("Logistic Regression", "Decision Tree"),
             ("Logistic Regression", "SVM (RBF)"), ("Gradient Boosting (benchmark)", "Random Forest")]
    diffs = pd.DataFrame([{"A": a, "B": b, **paired_auc_diff(yte.values, test_scores[a], test_scores[b])}
                          for a, b in pairs])
    diffs.to_csv(RESULTS / "auc_differences.csv", index=False, float_format="%.4f")
    print("\nPaired AUC differences (A - B):\n", diffs.round(4))

    # ---------- risk bands for a 3-tier decision policy ----------
    champion = "Random Forest"
    s = pd.Series(test_scores[champion], index=Xte.index)
    pct = s.rank(pct=True)
    bands = pd.cut(pct, [0, 0.60, 0.85, 0.95, 1.0],
                   labels=["A: lowest-risk 60%", "B: next 25%", "C: next 10%", "D: riskiest 5%"])
    rb = pd.DataFrame({"band": bands, "y": yte}).groupby("band", observed=True)["y"].agg(
        borrowers="size", default_rate="mean", defaults="sum")
    rb["share_of_all_defaults"] = rb["defaults"] / rb["defaults"].sum()
    rb.to_csv(RESULTS / "risk_bands.csv", float_format="%.4f")
    print("\nRisk bands (RF, test):\n", rb.round(4))

    # ---------- figures: ROC + PR ----------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for name in MODEL_ORDER:
        s = test_scores[name]
        fpr, tpr, _ = roc_curve(yte, s)
        p, r, _ = precision_recall_curve(yte, s)
        ax[0].plot(fpr, tpr, color=COLORS[name], lw=1.8,
                   label=f"{SHORT[name]}  AUC {table.loc[name, 'ROC_AUC']:.3f}")
        ax[1].plot(r, p, color=COLORS[name], lw=1.8,
                   label=f"{SHORT[name]}  AP {table.loc[name, 'PR_AUC']:.3f}")
    ax[0].plot([0, 1], [0, 1], color="#999999", ls="--", lw=0.8, label="Random guess")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="(a) ROC curves")
    ax[1].axhline(yte.mean(), color="#999999", ls="--", lw=0.8, label=f"Base rate {yte.mean():.1%}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall curves", ylim=(0, 1))
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_pr_curves.png", dpi=200)
    plt.close(fig)

    plot_summary(table, rb, yte.mean())

    # ---------- permutation importance (what drives the predictions) ----------
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(Xte), size=min(15_000, len(Xte)), replace=False)
    imp = {}
    for name in ["Random Forest", "Logistic Regression"]:
        r = permutation_importance(fitted[name], Xte.iloc[sample], yte.iloc[sample], scoring="roc_auc",
                                   n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
        imp[name] = pd.Series(r.importances_mean, index=FEATURES)
    imp = pd.DataFrame(imp).sort_values("Random Forest", ascending=False)
    imp.to_csv(RESULTS / "feature_importance.csv", float_format="%.5f")
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    yy = np.arange(len(top))
    ax.barh(yy + 0.21, top["Logistic Regression"], height=0.38, color=COLORS["Logistic Regression"],
            label="Logistic Regression")
    ax.barh(yy - 0.21, top["Random Forest"], height=0.38, color=COLORS["Random Forest"],
            label="Random Forest")
    ax.set_yticks(yy, top.index)
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    ax.set_title("What the models rely on (permutation importance, test set)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=200)
    plt.close(fig)

    with pd.option_context("display.width", 200):
        print("\n", table[["ROC_AUC", "AUC_CI_low", "AUC_CI_high", "PR_AUC", "KS", "Precision", "Recall",
                           "F1", "Caught_top15", "Fit_seconds"]].round(4))


def plot_summary(table, rb, base_rate):
    """Figure 1 of the report: AUC per model and default rate per risk group."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    names = MODEL_ORDER[::-1]
    yy = np.arange(len(names))
    auc = table.loc[names, "ROC_AUC"].values
    err = np.vstack([auc - table.loc[names, "AUC_CI_low"].values, table.loc[names, "AUC_CI_high"].values - auc])
    # dots + 95% ranges (not bars): the axis does not start at 0, and bars would exaggerate the gaps
    for i, n in enumerate(names):
        ax[0].errorbar(auc[i], i, xerr=err[:, [i]], fmt="o", ms=8, color=COLORS[n], ecolor=COLORS[n],
                       elinewidth=2, capsize=3)
        ax[0].text(table.loc[n, "AUC_CI_high"] + 0.002, i, f"{auc[i]:.3f}", va="center", fontsize=8)
    ax[0].set_yticks(yy, [SHORT[n].replace("GB (benchmark)", "Gradient boosting (ref.)").replace("LR", "Logistic regression")
                          .replace("DT", "Decision tree").replace("RF", "Random forest") for n in names])
    ax[0].set(xlim=(0.80, 0.89), xlabel="AUC on unseen test data (lines = 95% range)",
              title="(a) How well each model ranks borrowers")
    ax[0].grid(axis="y", visible=False)
    lbl = ["Safest 60%", "Next 25%", "Next 10%", "Riskiest 5%"]
    vals = rb["default_rate"].values * 100
    bars = ax[1].bar(lbl, vals, color=COLORS["Random Forest"], width=0.6)
    ax[1].bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=2, fontsize=8)
    ax[1].axhline(base_rate * 100, color="#999999", ls="--", lw=0.8)
    ax[1].text(-0.4, base_rate * 100 + 1.2, f"average {base_rate:.1%}", fontsize=7, color="#666666")
    ax[1].set(ylabel="Share who defaulted (%)", ylim=(0, 55),
              title="(b) Random forest risk groups (test data)")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_summary.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:   # redraw Figure 1 from saved results
        plot_summary(pd.read_csv(RESULTS / "model_comparison.csv", index_col=0),
                     pd.read_csv(RESULTS / "risk_bands.csv", index_col=0),
                     pd.read_csv(RESULTS / "test_scores.csv")["y"].mean())
    else:
        main()
