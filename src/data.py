"""Loading, cleaning and feature engineering for Give Me Some Credit.

Every step in `build_features` works row-by-row (no statistics are computed from the
data), so it is safe to run before the train/test split. Anything that *learns* from
data (median imputation, scaling) lives inside the sklearn pipelines in models.py and
is fit on the training set only.
"""
import numpy as np
import pandas as pd

from .config import DATA_RAW, TARGET

RENAME = {
    "SeriousDlqin2yrs": TARGET,
    "RevolvingUtilizationOfUnsecuredLines": "utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio_raw",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

LATE_COLS = ["late_30_59", "late_60_89", "late_90"]

# Final model inputs, grouped by where a lender would get them.
BUREAU_FEATURES = [            # come from the credit report
    "utilization", "late_30_59", "late_60_89", "late_90",
    "special_late_code", "open_credit_lines", "real_estate_loans",
]
APPLICATION_FEATURES = [       # what an applicant can tell you with no credit file
    "age", "monthly_income", "income_missing", "dependents", "debt_ratio", "monthly_debt",
]
FEATURES = BUREAU_FEATURES + APPLICATION_FEATURES

# Heavily right-skewed, non-negative columns that get log1p() for linear models / SVM
SKEWED = ["utilization", "late_30_59", "late_60_89", "late_90",
          "open_credit_lines", "real_estate_loans", "dependents", "debt_ratio",
          "monthly_debt", "monthly_income"]


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    return df.rename(columns=RENAME)


def build_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y). Missing values are left as NaN for the pipeline to impute."""
    df = raw.copy()
    y = df[TARGET].astype(int)

    # 1) Age: one record has age 0 -> treat as unknown.
    df.loc[df["age"] < 18, "age"] = np.nan

    # 2) Late-payment counts of 96 / 98 are not real counts. All 269 such rows share the
    #    same placeholder pattern (utilization = 0.9999999) and default 55% of the time,
    #    so we keep the information as a flag and blank out the fake counts.
    special = df[LATE_COLS].isin([96, 98]).any(axis=1)
    df["special_late_code"] = special.astype(int)
    df.loc[special, LATE_COLS] = np.nan
    # (A "total past due" sum of the three counts was tried and dropped. It overlaps with the
    #  three counts and flipped the sign of the 30-59 day coefficient in logistic regression,
    #  which would give nonsense denial reasons. Cost, measured with 3-fold cross-validation
    #  on the TRAINING set only: about 0.001 AUC for LR and 0.0002 for RF.)

    # 3) Income. Missing (and zero) income is informative: these borrowers default LESS
    #    often (5.6% vs 6.9%), so we add a flag instead of silently median-filling.
    income_missing = df["monthly_income"].isna() | (df["monthly_income"] <= 0)
    df["income_missing"] = income_missing.astype(int)
    df.loc[income_missing, "monthly_income"] = np.nan
    df["monthly_income"] = df["monthly_income"].clip(upper=100_000)

    # 4) DebtRatio quirk: when income is missing/zero, the column holds a *dollar amount*
    #    (median 1,159) rather than a ratio (median 0.30). Split it into two clean features.
    raw_ratio = df["debt_ratio_raw"]
    df["debt_ratio"] = raw_ratio.where(~income_missing).clip(upper=10)
    df["monthly_debt"] = (raw_ratio * df["monthly_income"]).where(~income_missing, raw_ratio)
    df["monthly_debt"] = df["monthly_debt"].clip(upper=50_000)

    # 5) Utilization above 10x the limit is not believable (those rows default at the
    #    base rate, 7%), so treat it as unknown; cap plausible over-limit values at 2.
    df.loc[df["utilization"] > 10, "utilization"] = np.nan
    df["utilization"] = df["utilization"].clip(upper=2)

    return df[FEATURES], y


def thin_file_mask(X: pd.DataFrame) -> pd.Series:
    """'Thin file' borrowers: <=2 open credit lines/loans and no real-estate loans."""
    return (X["open_credit_lines"] <= 2) & (X["real_estate_loans"] == 0)
