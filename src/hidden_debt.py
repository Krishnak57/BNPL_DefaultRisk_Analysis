"""Hidden-debt ("phantom debt") simulation.

Idea: treat each Give Me Some Credit record as the borrower's COMPLETE financial picture,
then simulate what a lender sees when part of it comes from Buy Now, Pay Later (BNPL)
loans that are not on the credit report. The outcome label is the real one, so any drop
in model performance is a real measurement of how much information the lender loses.

This replaces the original proposal's "add a simulated BNPL column" design, which could
not work: a column generated from the existing features carries no new information, and
a column generated from the label would leak the answer.

Every parameter below is taken from a published source (see README / report):
  * ~20% of consumers with a credit record used BNPL           (CFPB, Jan 2025 report)
  * BNPL use rises with card utilization: 75-100% utilization ~2.5x the rate at 10-25%
                                                                (Fed analysis cited by JPMorganChase Institute, 2026)
  * BNPL = 17% of BNPL borrowers' unsecured debt; 28% for ages 18-24 (CFPB, Jan 2025)
  * 63% have held several BNPL loans at once, 25% three or more   (LendingTree, 2026)
  * Seriously delinquent BNPL debt can be sent to collections, which IS reported, so
    90+ day lates stay visible; only shorter lates can be hidden.
"""
import numpy as np
import pandas as pd

BNPL_USER_RATE = 0.20
UTIL_MULTIPLIER = [(0.10, 0.6), (0.25, 1.0), (0.50, 1.5), (0.75, 2.0), (np.inf, 2.5)]
HIDDEN_DEBT_SHARE_MEAN = 0.17
HIDDEN_DEBT_SHARE_MEAN_YOUNG = 0.28   # age < 25
STACKED_LOANS_PROBS = {1: 0.37, 2: 0.38, 3: 0.25}
HIDDEN_LATE_SHARE = 0.50              # share of 30-89 day late events that were on BNPL loans


def assign_bnpl_users(X: pd.DataFrame, rng) -> np.ndarray:
    util = X["utilization"].fillna(X["utilization"].median()).to_numpy()
    mult = np.empty_like(util)
    lower = -np.inf
    for upper, m in UTIL_MULTIPLIER:
        mult[(util > lower) & (util <= upper)] = m
        lower = upper
    p = np.clip(mult / mult.mean() * BNPL_USER_RATE, 0, 0.95)
    return rng.random(len(X)) < p


def lender_view(X: pd.DataFrame, rng, hide_lates: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (what the lender sees, boolean mask of simulated BNPL users)."""
    V = X.copy()
    bnpl = assign_bnpl_users(X, rng)
    n = int(bnpl.sum())

    # 1) Part of the borrower's debt is BNPL and invisible -> debt looks smaller.
    young = (X["age"].fillna(50).to_numpy() < 25)[bnpl]
    mean = np.where(young, HIDDEN_DEBT_SHARE_MEAN_YOUNG, HIDDEN_DEBT_SHARE_MEAN)
    a = 2.0
    share = rng.beta(a, a * (1 - mean) / mean)
    for col in ("debt_ratio", "monthly_debt"):
        V.loc[bnpl, col] = X.loc[bnpl, col].to_numpy() * (1 - share)

    # 2) Stacked BNPL loans are missing from the count of open loans.
    k = rng.choice(list(STACKED_LOANS_PROBS), size=n, p=list(STACKED_LOANS_PROBS.values()))
    lines = X.loc[bnpl, "open_credit_lines"].to_numpy()
    V.loc[bnpl, "open_credit_lines"] = lines - np.minimum(k, lines)

    # 3) (optional) Shorter late payments that happened on BNPL loans are not reported.
    if hide_lates:
        for col in ("late_30_59", "late_60_89"):
            v = X.loc[bnpl, col].to_numpy()
            ok = ~np.isnan(v)
            hidden = np.zeros_like(v)
            hidden[ok] = rng.binomial(v[ok].astype(int), HIDDEN_LATE_SHARE)
            V.loc[bnpl, col] = v - hidden

    return V, bnpl
