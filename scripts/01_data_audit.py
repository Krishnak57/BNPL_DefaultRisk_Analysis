"""Step 1 - Data audit + the two EDA charts from the mid-term presentation.

Re-computes every data-quality number quoted in the mid presentation and the report,
so nobody has to trust a number they can't reproduce.

Run:  python scripts/01_data_audit.py
Outputs: results/data_audit.json, figures/eda_target.png, figures/eda_late_vs_default.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, RESULTS, TARGET
from src.data import LATE_COLS, build_features, load_raw, thin_file_mask
from src.plotting import COLORS, apply_style

apply_style()


def main():
    df = load_raw()
    y = df[TARGET]
    inc_missing = df["monthly_income"].isna()
    special = df[LATE_COLS].isin([96, 98]).any(axis=1)
    X, _ = build_features(df)
    thin = thin_file_mask(X)

    audit = {
        "rows": len(df), "predictor_columns": df.shape[1] - 1,
        "defaults": int(y.sum()), "non_defaults": int((y == 0).sum()), "default_rate": float(y.mean()),
        "missing_monthly_income": int(inc_missing.sum()), "missing_monthly_income_pct": float(inc_missing.mean()),
        "zero_monthly_income": int((df["monthly_income"] == 0).sum()),
        "missing_dependents": int(df["dependents"].isna().sum()),
        "missing_dependents_pct": float(df["dependents"].isna().mean()),
        "age_below_18": int((df["age"] < 18).sum()),
        "utilization_above_1": int((df["utilization"] > 1).sum()),
        "utilization_above_10": int((df["utilization"] > 10).sum()),
        "default_rate_utilization_above_10": float(y[df["utilization"] > 10].mean()),
        "rows_with_96_or_98_late_codes": int(special.sum()),
        "default_rate_96_98_rows": float(y[special].mean()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicates_with_missing_income_pct": float(df[df.duplicated(keep=False)]["monthly_income"].isna().mean()),
        "default_rate_income_missing": float(y[inc_missing].mean()),
        "default_rate_income_missing_or_zero": float(y[inc_missing | (df["monthly_income"] == 0)].mean()),
        "default_rate_income_positive": float(y[df["monthly_income"] > 0].mean()),
        "thin_file_any_late_pct": float((df.loc[thin, LATE_COLS].where(~df.loc[thin, LATE_COLS].isin([96, 98])).sum(axis=1) > 0).mean()),
        "established_any_late_pct": float((df.loc[~thin, LATE_COLS].where(~df.loc[~thin, LATE_COLS].isin([96, 98])).sum(axis=1) > 0).mean()),
        "default_rate_income_present": float(y[~inc_missing].mean()),
        "debt_ratio_median_income_missing": float(df.loc[inc_missing, "debt_ratio_raw"].median()),
        "debt_ratio_median_income_present": float(df.loc[~inc_missing, "debt_ratio_raw"].median()),
        "debt_ratio_above_1": int((df["debt_ratio_raw"] > 1).sum()),
        "debt_ratio_above_1_and_income_missing": int(((df["debt_ratio_raw"] > 1) & inc_missing).sum()),
        "thin_file_borrowers": int(thin.sum()), "thin_file_pct": float(thin.mean()),
        "default_rate_thin_file": float(y[thin].mean()), "default_rate_established": float(y[~thin].mean()),
    }
    ok = ~special
    late = df.loc[ok, "late_90"].clip(upper=3)
    audit["default_rate_by_prior_90day_lates"] = {f"{int(k)}{'+' if k == 3 else ''}": float(v)
                                                 for k, v in y[ok].groupby(late).mean().items()}
    (RESULTS / "data_audit.json").write_text(json.dumps(audit, indent=2))
    for k, v in audit.items():
        print(f"{k:45s} {v}")

    # EDA chart 1 - class balance
    fig, ax = plt.subplots(figsize=(4.5, 3))
    counts = y.value_counts().sort_index()
    bars = ax.bar(["No serious delinquency", "Serious delinquency"], counts.values,
                  color=[COLORS["Logistic Regression"], COLORS["Decision Tree"]], width=0.55)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], padding=2)
    ax.set(ylabel="Borrowers", title="Target is imbalanced (6.7% default)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIGURES / "eda_target.png", dpi=200); plt.close(fig)

    # EDA chart 2 - prior 90-day lates vs default rate
    rates = pd.Series(audit["default_rate_by_prior_90day_lates"])
    fig, ax = plt.subplots(figsize=(4.5, 3))
    bars = ax.bar(rates.index, rates.values * 100, color=COLORS["Logistic Regression"], width=0.55)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in rates.values * 100], padding=2)
    ax.set(xlabel="Previous 90+ day late payments", ylabel="Serious delinquency rate (%)",
           title="Past lateness predicts future default")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIGURES / "eda_late_vs_default.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
