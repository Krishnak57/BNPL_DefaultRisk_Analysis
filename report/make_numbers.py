"""Collect every number quoted in the report from results/ into report/numbers.json,
so the report can be rebuilt automatically after re-running the analysis.

    python report/make_numbers.py && node report/build_report.js
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def f3(x):
    return f"{x:.3f}"


audit = json.loads((R / "data_audit.json").read_text())
mc = pd.read_csv(R / "model_comparison.csv", index_col=0)
diffs = pd.read_csv(R / "auc_differences.csv")
params = json.loads((R / "best_params.json").read_text())
imp = pd.read_csv(R / "feature_importance.csv", index_col=0)
tf = pd.read_csv(R / "thin_file_auc.csv", index_col=0)
rb = pd.read_csv(R / "risk_bands.csv", index_col=0)
hd = pd.read_csv(R / "hidden_debt_summary.csv")

N = {}
# ---- data ----
N["rows"] = f"{audit['rows']:,}"
N["defaults"] = f"{audit['defaults']:,}"
N["default_rate"] = pct(audit["default_rate"], 2)
N["inc_missing_or_zero"] = f"{audit['missing_monthly_income'] + audit['zero_monthly_income']:,}"
N["inc_missing_or_zero_pct"] = pct((audit['missing_monthly_income'] + audit['zero_monthly_income']) / audit['rows'])
N["dr_inc_missing"] = pct(audit["default_rate_income_missing_or_zero"])
N["dr_inc_present"] = pct(audit["default_rate_income_positive"])
N["thin_any_late"] = pct(audit["thin_file_any_late_pct"], 0)
N["est_any_late"] = pct(audit["established_any_late_pct"], 0)
N["debt_ratio_gt1"] = f"{audit['debt_ratio_above_1']:,}"
N["debt_ratio_gt1_incmiss"] = f"{audit['debt_ratio_above_1_and_income_missing']:,}"
N["dr_median_missing"] = f"{audit['debt_ratio_median_income_missing']:,.0f}"
N["dr_median_present"] = f"{audit['debt_ratio_median_income_present']:.2f}"
N["late_codes"] = f"{audit['rows_with_96_or_98_late_codes']:,}"
N["late_codes_dr"] = pct(audit["default_rate_96_98_rows"])
N["util10"] = f"{audit['utilization_above_10']:,}"
N["util10_dr"] = pct(audit["default_rate_utilization_above_10"])
N["dep_missing"] = f"{audit['missing_dependents']:,}"
N["dep_missing_pct"] = pct(audit["missing_dependents_pct"])
N["dupes"] = f"{audit['exact_duplicate_rows']:,}"
N["dupes_incmiss"] = pct(audit["duplicates_with_missing_income_pct"], 0)
N["thin_n"] = f"{audit['thin_file_borrowers']:,}"
N["thin_pct"] = pct(audit["thin_file_pct"])
N["thin_dr"] = pct(audit["default_rate_thin_file"])
N["est_dr"] = pct(audit["default_rate_established"])
lr = audit["default_rate_by_prior_90day_lates"]
N["late0_dr"], N["late3_dr"] = pct(lr["0"]), pct(lr["3+"])

# ---- models ----
short = {"Logistic Regression": "LR", "Decision Tree": "DT", "Random Forest": "RF",
         "SVM (RBF)": "SVM", "Gradient Boosting (benchmark)": "GB"}
N["table2"] = []
for m, row in mc.iterrows():
    N["table2"].append({
        "model": m, "auc": f"{row.ROC_AUC:.3f} [{row.AUC_CI_low:.3f}, {row.AUC_CI_high:.3f}]",
        "pr": f3(row.PR_AUC), "ks": f3(row.KS), "p": f3(row.Precision), "r": f3(row.Recall),
        "f1": f3(row.F1), "flag": pct(row.Flagged_share, 1), "fit": f"{row.Fit_seconds:.1f}",
        "auc_only": f3(row.ROC_AUC), "ci": f"{row.AUC_CI_low:.3f}\u2013{row.AUC_CI_high:.3f}",
        "p_pct": pct(row.Precision, 0), "r_pct": pct(row.Recall, 0), "cap": pct(row.Caught_top15, 1)})
    k = short[m]
    N[f"{k}_auc"], N[f"{k}_pr"], N[f"{k}_ks"] = f3(row.ROC_AUC), f3(row.PR_AUC), f3(row.KS)
    N[f"{k}_flag"], N[f"{k}_p"], N[f"{k}_r"] = pct(row.Flagged_share, 0), pct(row.Precision, 0), pct(row.Recall, 0)
    N[f"{k}_cap"] = pct(row.Caught_top15, 1)
for _, d in diffs.iterrows():
    k = f"diff_{short[d.A]}_{short[d.B]}"
    N[k] = f"{d.AUC_diff:+.3f}"
    N[k + "_ci"] = f"{d.CI_low:.3f} to {d.CI_high:.3f}"
    N[k + "_share"] = pct(d.share_of_resamples_A_better, 0)
for m, p in params.items():
    N[f"params_{short[m]}"] = p["params"]
N["imp_util_rf"], N["imp_util_lr"] = f3(imp.loc["utilization", "Random Forest"]), f3(imp.loc["utilization", "Logistic Regression"])
lates = imp.loc[["late_30_59", "late_60_89", "late_90"]]
N["imp_late_min"] = f3(lates.values.min())
N["imp_late_max"] = f3(lates.values.max())
N["imp_debt_max"] = f3(imp.loc[["debt_ratio", "monthly_income", "monthly_debt"]].values.max())
N["thin_auc_rf"], N["est_auc_rf"] = f3(tf.loc["Random Forest", "AUC_thin_file"]), f3(tf.loc["Random Forest", "AUC_established"])
bands = rb["default_rate"].tolist()
N["band_dr"] = [pct(b) for b in bands]
N["top15_share"] = pct(rb["share_of_all_defaults"].iloc[2:].sum(), 0)

# ---- hidden debt ----
def g(model, setup, view, col):
    return hd[(hd.model == model) & (hd.setup == setup) & (hd.view == view)][col].iloc[0]

views = ["Full information", "A: Hidden BNPL debt", "B: Hidden BNPL debt + lates", "C: No credit file"]
N["table3"] = []
for v in views:
    row = {"view": v,
           "auc": f"{g('Random Forest', 'Retrained', v, 'auc_mean'):.3f} ({g('Logistic Regression', 'Retrained', v, 'auc_mean'):.3f})",
           "cap": f"{pct(g('Random Forest', 'Retrained', v, 'capture_all_mean'))} ({pct(g('Logistic Regression', 'Retrained', v, 'capture_all_mean'))})"}
    if v.startswith(("A", "B")):
        row["bnpl"] = (f"{pct(g('Random Forest', 'Retrained', v, 'capture_bnpl_full_info_mean'))} → "
                       f"{pct(g('Random Forest', 'Retrained', v, 'capture_bnpl_mean'))}")
        s_rf = g("Random Forest", "Stale model", v, "slipped_through_mean")
        s_lr = g("Logistic Regression", "Stale model", v, "slipped_through_mean")
        nd = g("Random Forest", "Stale model", v, "bnpl_defaulters_mean")
        row["slip"] = f"{pct(s_rf / nd)} ({pct(s_lr / nd)})"
    else:
        row["bnpl"] = row["slip"] = "—"
    N["table3"].append(row)

B = "B: Hidden BNPL debt + lates"
A = "A: Hidden BNPL debt"
N["bnpl_share"] = pct(g("Random Forest", "Retrained", B, "bnpl_share_mean"), 0)
N["bnpl_dr"] = pct(g("Random Forest", "Retrained", A, "bnpl_default_rate_mean"))
full_auc = g('Random Forest', 'Retrained', 'Full information', 'auc_mean')
N["A_auc_change"] = f"{abs(g('Random Forest', 'Retrained', A, 'auc_mean') - full_auc):.4f}"
N["B_auc_change"] = f"{abs(g('Random Forest', 'Retrained', B, 'auc_mean') - full_auc):.3f}"
N["B_bnpl_full"] = pct(g("Random Forest", "Retrained", B, "capture_bnpl_full_info_mean"))
N["B_bnpl_retrained"] = pct(g("Random Forest", "Retrained", B, "capture_bnpl_mean"))
N["B_slip_rf"] = pct(g("Random Forest", "Stale model", B, "slipped_through_mean") / g("Random Forest", "Stale model", B, "bnpl_defaulters_mean"))
N["B_slip_lr"] = pct(g("Logistic Regression", "Stale model", B, "slipped_through_mean") / g("Logistic Regression", "Stale model", B, "bnpl_defaulters_mean"))
full_pd, hid_pd = g("Random Forest", "Stale model", B, "mean_pd_bnpl_full_mean"), g("Random Forest", "Stale model", B, "mean_pd_bnpl_hidden_mean")
N["B_score_drop"] = pct((full_pd - hid_pd) / full_pd)
N["C_auc_rf"] = f3(g("Random Forest", "Retrained", "C: No credit file", "auc_mean"))
N["C_auc_lr"] = f3(g("Logistic Regression", "Retrained", "C: No credit file", "auc_mean"))
N["C_cap_rf"] = pct(g("Random Forest", "Retrained", "C: No credit file", "capture_all_mean"), 0)
N["full_cap_rf"] = pct(g("Random Forest", "Retrained", "Full information", "capture_all_mean"), 0)

rob = json.loads((R / "robustness.json").read_text())
N["shuffle_lr_mean"] = f3(rob["shuffled_labels"]["Logistic Regression"]["mean"])
N["split_rf_mean"] = f3(rob["other_splits"]["mean"]["Random Forest"])
N["same_rank"] = rob["other_splits"]["same_ranking_every_split"]
N["raw_lr_auc"] = f"{rob['lr_raw_vs_clean']['raw_columns']:.2f}"
N["dupes_in_both"] = rob["duplicates"]["test_rows_matching_train"]
fl = sorted(mc.loc[["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting (benchmark)"], "Flagged_share"])
N["flag_range"] = f"{100*fl[0]:.0f}\u2013{100*fl[-1]:.0f}%"

(Path(__file__).parent / "numbers.json").write_text(json.dumps(N, indent=2, ensure_ascii=False))
print(json.dumps(N, indent=1, ensure_ascii=False))
