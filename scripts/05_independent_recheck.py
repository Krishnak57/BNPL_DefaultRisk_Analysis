"""Step 5 - Independent re-check of the numbers in the report.

Shares NO code with src/: it reads the raw CSV with plain pandas, computes AUC with the
Mann-Whitney rank formula, KS with scipy, and precision/recall by counting. It then
compares its answers with the project's results files and prints OK or XX for each.

Run AFTER 01 and 02:   python scripts/05_independent_recheck.py
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, ks_2samp

from pathlib import Path
P = str(Path(__file__).resolve().parents[1]) + "/"
raw = pd.read_csv(P + "data/raw/cs-training.csv")
raw = raw.rename(columns={"Unnamed: 0": "id"}).set_index("id")
y = raw["SeriousDlqin2yrs"]
inc = raw["MonthlyIncome"]
L = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfTimes90DaysLate"]
problems = []
def check(name, mine, theirs, tol=1e-9):
    ok = abs(float(mine) - float(theirs)) <= tol
    print(f"{'OK ' if ok else 'XX '} {name:55s} independent={mine}  project={theirs}")
    if not ok: problems.append(name)

A = json.load(open(P + "results/data_audit.json"))
check("rows", len(raw), A["rows"]); check("defaults", int(y.sum()), A["defaults"])
check("missing income", int(inc.isna().sum()), A["missing_monthly_income"])
check("zero income", int((inc == 0).sum()), A["zero_monthly_income"])
check("missing dependents", int(raw.NumberOfDependents.isna().sum()), A["missing_dependents"])
check("96/98 rows", int(raw[L].isin([96, 98]).any(axis=1).sum()), A["rows_with_96_or_98_late_codes"])
check("util>10", int((raw.RevolvingUtilizationOfUnsecuredLines > 10).sum()), A["utilization_above_10"])
check("duplicates", int(raw.duplicated().sum()), A["exact_duplicate_rows"])
check("DebtRatio>1 & income missing", int(((raw.DebtRatio > 1) & inc.isna()).sum()), A["debt_ratio_above_1_and_income_missing"])
thin = (raw.NumberOfOpenCreditLinesAndLoans <= 2) & (raw.NumberRealEstateLoansOrLines == 0)
check("thin-file count", int(thin.sum()), A["thin_file_borrowers"])
# things the report text claims but the audit did not compute directly
mz = inc.isna() | (inc == 0)
print("\nExtra facts for the report:")
print("  default rate, income missing OR zero:", round(y[mz].mean(), 4), " vs income present & >0:", round(y[~mz].mean(), 4))
print("  default rate, income missing only:", round(y[inc.isna()].mean(), 4))
sp = raw[L].isin([96, 98]).any(axis=1)
print("  96/98 rows: distinct utilization values:", raw.loc[sp, "RevolvingUtilizationOfUnsecuredLines"].unique()[:5],
      " all three late cols coded:", bool(raw.loc[sp, L].isin([96, 98]).all(axis=1).all()))
print("  util>1 (all) default rate:", round(y[raw.RevolvingUtilizationOfUnsecuredLines > 1].mean(), 4))
print("  thin-file: share with ANY 30+ day late record:", round((raw.loc[thin, L].replace({96: np.nan, 98: np.nan}).sum(axis=1) > 0).mean(), 4),
      " others:", round((raw.loc[~thin, L].replace({96: np.nan, 98: np.nan}).sum(axis=1) > 0).mean(), 4))

# ---------- metrics recomputed from the saved test scores ----------
S = pd.read_csv(P + "results/test_scores.csv", index_col=0)
check("test labels match raw labels (alignment)", int((S["y"] != y.loc[S.index]).sum()), 0)
check("test size", len(S), 30000); print("  test defaulters:", int(S.y.sum()))
M = pd.read_csv(P + "results/model_comparison.csv", index_col=0)
def auc_rank(t, s):
    r = rankdata(s); n1 = t.sum(); n0 = len(t) - n1
    return (r[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
for m in M.index:
    t, s = S.y.values, S[m].values
    check(f"{m}: AUC", round(auc_rank(t, s), 4), M.loc[m, "ROC_AUC"], 1e-4)
    check(f"{m}: KS", round(ks_2samp(s[t == 1], s[t == 0]).statistic, 4), M.loc[m, "KS"], 1e-4)
    f = s >= M.loc[m, "Threshold"] - 1e-9   # same flagging rule as the project (tie tolerance)
    tp = (f & (t == 1)).sum(); fp = (f & (t == 0)).sum(); fn = (~f & (t == 1)).sum()
    check(f"{m}: precision", round(tp / (tp + fp), 4), M.loc[m, "Precision"], 1e-3)
    check(f"{m}: recall", round(tp / (tp + fn), 4), M.loc[m, "Recall"], 1e-3)
    check(f"{m}: flagged share", round(f.mean(), 4), M.loc[m, "Flagged_share"], 1e-3)
# thin-file AUC from the RAW columns (independent mask)
tt = thin.loc[S.index].values
T = pd.read_csv(P + "results/thin_file_auc.csv", index_col=0)
check("RF thin-file AUC", round(auc_rank(S.y.values[tt], S["Random Forest"].values[tt]), 4), T.loc["Random Forest", "AUC_thin_file"], 1e-4)
check("RF established AUC", round(auc_rank(S.y.values[~tt], S["Random Forest"].values[~tt]), 4), T.loc["Random Forest", "AUC_established"], 1e-4)
# risk bands by plain sorting
s = S["Random Forest"].values; t = S.y.values
order = np.argsort(s, kind="mergesort"); n = len(s)
cuts = [0, int(0.60 * n), int(0.85 * n), int(0.95 * n), n]
R = pd.read_csv(P + "results/risk_bands.csv", index_col=0)
for i, b in enumerate(R.index):
    idx = order[cuts[i]:cuts[i + 1]]
    check(f"risk band {b} default rate", round(t[idx].mean(), 4), R.loc[b, "default_rate"], 2e-3)
print("\nPROBLEMS:", problems or "none")
sys.exit(1 if problems else 0)
