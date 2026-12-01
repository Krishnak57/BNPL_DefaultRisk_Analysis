# Predicting Loan Default Risk When Borrowers Have Hidden, Unreported Debt

DTSC 3010 semester project: Nansu Baniya, Aarya Poudel, Krishna Khanal (UNT, Fall 2026)

Most "pay in 4" Buy Now, Pay Later (BNPL) loans never reach the credit bureaus, so a lender
reviewing an application can't see part of the borrower's debt or payment history. This
project does two things:

1. **Compares four classifiers** (Logistic Regression, Decision Tree, Random Forest and an
   RBF-kernel SVM, plus a gradient-boosting industry benchmark) on 150,000 real borrowers
   from Kaggle's *Give Me Some Credit*.
2. **Measures what a lender loses when BNPL debt is invisible.** Each record is treated as
   the borrower's complete picture. We then hide a realistic slice of it (BNPL balances,
   stacked loans, short late payments) using parameters from the CFPB, the Federal Reserve
   and LendingTree, and measure the drop in accuracy. The outcomes are real, so the
   drop is a real number.

## Headline results (30,000-borrower held-out test set)

| Model | ROC-AUC [95% CI] | PR-AUC | KS | Recall | Precision |
|---|---|---|---|---|---|
| Logistic Regression | 0.862 [0.852, 0.870] | 0.395 | 0.567 | 0.486 | 0.413 |
| Decision Tree | 0.858 [0.849, 0.866] | 0.370 | 0.569 | 0.477 | 0.405 |
| **Random Forest** | **0.867 [0.858, 0.874]** | 0.396 | 0.581 | 0.495 | 0.400 |
| SVM (RBF, 25k-row subsample) | 0.851 [0.842, 0.859] | 0.294 | 0.572 | 0.595 | 0.325 |
| Gradient Boosting (benchmark) | 0.869 [0.861, 0.876] | 0.410 | 0.587 | 0.534 | 0.388 |

What the lender can see, and how well the Random Forest does with it:

| Lender's view | ROC-AUC | Defaulters caught in riskiest 15% |
|---|---|---|
| Full information | 0.867 | 65% |
| A: BNPL balances + stacked loans hidden | 0.867 | 65% |
| B: A + half of BNPL users' 30–89 day lates hidden | 0.864 | 65% (BNPL-user defaulters: 74% → 69%) |
| C: No credit file at all (application data only) | 0.693 | 33% |

**What this shows:** hidden BNPL *balances* barely matter, because BNPL users already stand
out through high card utilization. Hidden BNPL *repayment behavior* does matter: a model
built on complete data lets about 8% of the BNPL users who later default slip below the
review cutoff (about 10% for logistic regression). Having *no credit history at all* is the real problem, cutting the
defaulters caught in half. So the value lies in repayment-behavior data: BNPL payment
reporting (Affirm → Experian/TransUnion, FICO Score 10 BNPL) and cash-flow data for
applicants with no credit file.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate      # optional but recommended
pip install -r requirements.txt
python run_all.py                                          # ~10 min; or run scripts/ one by one
```

| Step | Script | Produces |
|---|---|---|
| 0 | `scripts/00_get_data.py` | `data/raw/cs-training.csv` (checks SHA-256) |
| 1 | `scripts/01_data_audit.py` | `results/data_audit.json`, EDA charts |
| 2 | `scripts/02_train_models.py` | model comparison, significance tests, thin-file AUC, risk bands, ROC/PR + importance charts |
| 3 | `scripts/03_hidden_debt_experiment.py` | hidden-debt results + chart (`--plot-only` redraws the chart) |

Code lives in `src/`: `data.py` (cleaning and features), `models.py` (pipelines and grids),
`evaluate.py` (metrics), `hidden_debt.py` (simulation, with every parameter sourced in
the docstring) and `plotting.py`.

## Data-quality fixes (all verified in `results/data_audit.json`)

- **DebtRatio is a dollar amount whenever income is missing** (median 1,159 vs 0.30). It
  is split into `debt_ratio` and `monthly_debt`.
- **Missing income is informative:** those borrowers default *less* (5.6% vs 6.9%), so
  they get a flag plus a median fill.
- **Late-payment codes 96/98** (269 rows, 55% default) are kept as a flag; the fake counts
  are blanked.
- **Utilization > 10** (241 rows) defaults at the base rate, so it is treated as missing.
  Values are capped at 2.
- All imputation and scaling is fit on the training split only, inside sklearn pipelines.
- The decision threshold is picked on out-of-fold *training* predictions, never on the
  test set.

## Why we didn't add a "simulated BNPL column"

The proposal planned to generate a BNPL-loan count from existing columns and test whether
adding it improves the model. That can't work. A column built from existing features
holds no new information, and a column built using the label leaks the answer. The
masking design above answers the same question honestly.
