"""Step 3 - How much does a lender lose when BNPL debt is invisible?

Run AFTER scripts/02_train_models.py (it reuses the same train/test split and tuned
hyper-parameters):   python scripts/03_hidden_debt_experiment.py

Lender "views" compared (same borrowers, same true outcomes):
  Full information       - everything in the record is visible
  A  Hidden BNPL debt    - BNPL users' BNPL balances and stacked loans are missing
  B  A + hidden BNPL lates - also half of their 30-89 day late payments are missing
  C  No credit file      - application data only (age, income, dependents, debt);
                           the "credit invisible / thin-file" applicant

Two questions, two set-ups:
  Retrained : the lender trains AND scores on the partial view -> pure information loss
  Stale model: the lender keeps a model trained on complete data and scores applicants
               whose BNPL debt is hidden -> how many risky borrowers slip through

Outputs: results/hidden_debt_results.csv, results/hidden_debt_summary.csv,
         figures/hidden_debt.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, RANDOM_STATE, RESULTS, SIM_REPEATS
from src.data import APPLICATION_FEATURES, FEATURES, build_features, load_raw
from src.hidden_debt import lender_view
from src.models import build
from src.plotting import COLORS, apply_style

apply_style()

MODELS = ["Logistic Regression", "Random Forest"]
REVIEW_SHARE = 0.15   # lender sends the riskiest 15% of applicants to decline/manual review


def capture(y, s, cutoff):
    """Share of actual defaulters whose score is at/above the review cutoff."""
    y = np.asarray(y)
    return float((s[y == 1] >= cutoff).mean()) if y.sum() else np.nan


def main():
    X, y = build_features(load_raw())
    split = np.load(RESULTS / "split.npz")
    Xtr, Xte = X.iloc[split["train"]], X.iloc[split["test"]]
    ytr, yte = y.iloc[split["train"]].to_numpy(), y.iloc[split["test"]].to_numpy()
    params = {k: v["params"] for k, v in json.loads((RESULTS / "best_params.json").read_text()).items()}

    rows = []
    for name in MODELS:
        # ---- full-information model (also serves as the "stale" model) ----
        full = build(name, FEATURES, **params[name]).fit(Xtr, ytr)
        s_tr_full = full.predict_proba(Xtr)[:, 1]
        cutoff = np.quantile(s_tr_full, 1 - REVIEW_SHARE)   # set on TRAINING data
        s_full = full.predict_proba(Xte)[:, 1]
        rows.append({"model": name, "view": "Full information", "setup": "Retrained", "repeat": 0,
                     "auc": roc_auc_score(yte, s_full), "capture_all": capture(yte, s_full, cutoff)})

        # ---- C: no credit file (deterministic, one run) ----
        nf = build(name, APPLICATION_FEATURES, **params[name]).fit(Xtr[APPLICATION_FEATURES], ytr)
        s_nf = nf.predict_proba(Xte[APPLICATION_FEATURES])[:, 1]
        c_nf = np.quantile(nf.predict_proba(Xtr[APPLICATION_FEATURES])[:, 1], 1 - REVIEW_SHARE)
        rows.append({"model": name, "view": "C: No credit file", "setup": "Retrained", "repeat": 0,
                     "auc": roc_auc_score(yte, s_nf), "capture_all": capture(yte, s_nf, c_nf)})

        # ---- A and B: hidden BNPL debt, repeated with different random draws ----
        for view, hide_lates in [("A: Hidden BNPL debt", False), ("B: Hidden BNPL debt + lates", True)]:
            for r in range(SIM_REPEATS):
                rng = np.random.default_rng(RANDOM_STATE + 100 * r + (7 if hide_lates else 0))
                Vtr, _ = lender_view(Xtr, rng, hide_lates)
                Vte, bnpl_te = lender_view(Xte, rng, hide_lates)
                yb = yte[bnpl_te]

                # Retrained on the partial view
                m = build(name, FEATURES, **params[name]).fit(Vtr, ytr)
                s_v = m.predict_proba(Vte)[:, 1]
                c_v = np.quantile(m.predict_proba(Vtr)[:, 1], 1 - REVIEW_SHARE)
                rows.append({"model": name, "view": view, "setup": "Retrained", "repeat": r,
                             "auc": roc_auc_score(yte, s_v), "capture_all": capture(yte, s_v, c_v),
                             "bnpl_share": bnpl_te.mean(), "bnpl_default_rate": yb.mean(),
                             "capture_bnpl": capture(yb, s_v[bnpl_te], c_v),
                             "capture_bnpl_full_info": capture(yb, s_full[bnpl_te], cutoff)})

                # Stale model: trained on full info, scoring applicants with hidden debt
                s_st = full.predict_proba(Vte)[:, 1]
                caught_full = s_full[bnpl_te][yb == 1] >= cutoff
                caught_stale = s_st[bnpl_te][yb == 1] >= cutoff
                rows.append({"model": name, "view": view, "setup": "Stale model", "repeat": r,
                             "auc": roc_auc_score(yte, s_st), "capture_all": capture(yte, s_st, cutoff),
                             "bnpl_share": bnpl_te.mean(), "bnpl_default_rate": yb.mean(),
                             "capture_bnpl": capture(yb, s_st[bnpl_te], cutoff),
                             "capture_bnpl_full_info": capture(yb, s_full[bnpl_te], cutoff),
                             "bnpl_defaulters": int((yb == 1).sum()),
                             "slipped_through": int((caught_full & ~caught_stale).sum()),
                             "mean_pd_bnpl_full": float(s_full[bnpl_te].mean()),
                             "mean_pd_bnpl_hidden": float(s_st[bnpl_te].mean())})
            print(f"{name:20s} {view:30s} done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "hidden_debt_results.csv", index=False, float_format="%.5f")
    order = ["Full information", "A: Hidden BNPL debt", "B: Hidden BNPL debt + lates", "C: No credit file"]
    summ = (res.groupby(["model", "setup", "view"]).agg(["mean", "std"]).drop(columns="repeat", level=0))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.dropna(axis=1, how="all").reset_index()
    summ["view"] = pd.Categorical(summ["view"], order, ordered=True)
    summ = summ.sort_values(["model", "setup", "view"])
    summ.to_csv(RESULTS / "hidden_debt_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ.round(4).to_string(index=False))

    plot(summ)


def plot(summ):
    order = ["Full information", "A: Hidden BNPL debt", "B: Hidden BNPL debt + lates", "C: No credit file"]
    rt = summ[summ.setup == "Retrained"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    x = np.arange(len(order))
    w = 0.36
    for i, name in enumerate(MODELS):
        d = rt[rt.model == name].set_index("view").reindex(order)
        off = (i - 0.5) * (w + 0.02)
        for a, col in ((ax[0], "auc"), (ax[1], "capture_all")):
            bars = a.bar(x + off, d[f"{col}_mean"], w, color=COLORS[name], label=name,
                         yerr=d[f"{col}_std"].fillna(0), capsize=2, error_kw={"lw": 0.8})
            a.bar_label(bars, fmt="%.3f" if col == "auc" else "%.2f", fontsize=7, padding=2)
    labels = ["Full\ninformation", "A: hidden\nBNPL debt", "B: A + hidden\nBNPL late pays",
              "C: no credit file\n(application only)"]
    ax[0].set(ylim=(0.5, 0.9), ylabel="Test ROC-AUC (0.5 = random)", title="(a) Ranking accuracy")
    ax[1].set(ylim=(0, 0.75), ylabel="Share of all defaulters flagged",
              title=f"(b) Defaulters caught when the riskiest {REVIEW_SHARE:.0%} are flagged")
    for a in ax:
        a.set_xticks(x, labels, fontsize=8)
        a.grid(axis="x", visible=False)
    handles, names = ax[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "hidden_debt.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:   # redraw the figure from saved results without re-running
        plot(pd.read_csv(RESULTS / "hidden_debt_summary.csv"))
    else:
        main()
