# Predicting Loan Default Risk When Borrowers Have Hidden, Unreported Debt

DTSC 3010 final project, University of North Texas, Fall 2026
Nansu Baniya, Aarya Poudel, Krishna Khanal

The full write-up is in `report/BNPL_Default_Risk_Report.docx` (PDF copy next to it).

## What this project is about

When someone applies for a loan, the lender wants to know one thing: will this person
pay it back? We built a model that learns from 150,000 past borrowers which patterns
came before someone fell 90 or more days behind on payments. It then gives every new
applicant a risk score.

Two things make that harder today:

1. **Buy Now, Pay Later (BNPL) loans.** Plans like "pay in 4" usually don't show up on
   credit reports, so a lender can't see all of a person's debts or late payments.
2. **People with no credit history.** Some applicants have no credit file at all, or one
   too thin to score.

So we asked three questions:

- Which of the four methods we learned (logistic regression, decision tree, random forest,
  support vector machine) predicts best? The winner is our final model.
- How much accuracy does a lender lose when BNPL debt and late payments are hidden?
- How well can anyone predict for a person with no credit file?

## What we found

**Our final model is a random forest.** We tested it on 30,000 borrowers it had never
seen. Given one person who defaulted and one who didn't, it gave the defaulter the higher
risk score 86.7% of the time (AUC 0.867; 0.5 would be a coin flip). The 15% of
applicants it rated riskiest included 65% of everyone who later defaulted. In its safest
60%, only 1.2% defaulted. In its riskiest 5%, 48.3% did.

| Model | AUC | Defaulters caught if the riskiest 15% are reviewed |
|---|---|---|
| Logistic regression | 0.862 | 65.3% |
| Decision tree | 0.858 | 64.1% |
| **Random forest (final model)** | **0.867** | 65.2% |
| Support vector machine (trained on 25,000 rows) | 0.851 | 65.2% |
| Gradient boosting (outside reference, not covered in class) | 0.869 | 66.2% |

Random forest beat logistic regression every time we re-drew the test set (500 tries), and
the model order stayed the same on five other random splits. But the practical gap is
small: whichever model a lender uses, reviewing the riskiest 15% catches 64-66% of future
defaulters. Logistic regression is almost as good and easier to explain, which matters
because U.S. law requires lenders to give specific reasons when they turn someone down.

**Hidden BNPL debt.** We took each borrower's record as their full picture, then hid the
part a lender wouldn't see if some of it came from BNPL loans:

| What the lender can see | AUC (random forest) | Defaulters caught in riskiest 15% |
|---|---|---|
| Everything | 0.867 | 65% |
| A: BNPL balances and loan counts hidden | 0.867 | 65% |
| B: A, plus half of BNPL users' 30-89 day late payments hidden | 0.864 | 65% |
| C: No credit file at all (only age, income, dependents, debt) | 0.693 | 33% |

In plain words:

- Hiding **how much** BNPL debt someone has barely matters. BNPL users already stand out
  because they use more of their credit card limits, and the lender can still see that.
- Hiding **whether they paid on time** matters for those people. A model built on complete
  data missed 7.7% of the BNPL users who later defaulted (9.7% for logistic regression).
- Having **no credit history at all** is the real problem: the model catches only half as
  many future defaulters.

## Words used in this project

- **Default:** becoming 90 or more days late on a payment within two years.
- **Training set / test set:** we built the models on 120,000 borrowers and graded them on
  30,000 others they had never seen.
- **AUC:** the chance the model gives a defaulter a higher risk score than a non-defaulter.
  0.5 means guessing; 1.0 means perfect.
- **Precision:** of the people the model flags, the share who really defaulted.
- **Recall:** of the people who defaulted, the share the model flagged.
- **Cross-validation:** a way to pick model settings using only the training data (train on
  two thirds, check on the last third, rotate).
- **Thin-file borrower:** someone with two or fewer open credit lines and no real-estate loan.

## How we checked our own work

We didn't want to trust any number just because the code printed it, so the project
includes checks that try to break the results:

- `scripts/05_independent_recheck.py` recomputes every number in the report with separate
  code that shares nothing with the main project. Every check passes.
- Models trained on randomly shuffled outcomes did no better than a coin flip (logistic
  regression averaged 0.505), so nothing from the test set leaked into training.
- 163 duplicate rows ended up in both the training and test data; removing them changed
  the random forest AUC by 0.0002.
- The model ranking held on five other random splits of the data.
- On the raw, uncleaned columns, logistic regression scored only 0.80, so the data
  cleaning below is what made it competitive.
- Every outside statistic in the report was checked against its original source.

## Problems we found in the data and fixed

- **Debt ratio is a dollar amount whenever income is missing** (typical value 1,159 instead
  of 0.30). We split it into a clean debt ratio and a monthly debt amount.
- **Missing income is a signal.** People with no income listed defaulted *less*
  (5.5% vs 7.0%), so we added a yes/no "income missing" column.
- **Late-payment counts of 96 or 98** (269 people) are codes, not counts. We kept a flag
  and treated the counts as unknown.
- **Card utilization above 10 times the limit** (241 people) looks like data errors, so we
  treated it as unknown.

## What changed from our proposal

The proposal planned to add a made-up "number of BNPL loans" column and see if it helped.
That can't work. If the column is built from the other columns, it tells the model nothing
new. If it is built using the answer, the model is cheating. The hidden-debt test above
answers the same question honestly.

## Limitations

The dataset has no real BNPL loans, so the hidden-debt settings come from surveys (CFPB,
Federal Reserve, LendingTree) plus one assumption: that half of BNPL users' 30-89 day late
payments are hidden. The data were released in 2011, before BNPL was common. Debt amounts
predicted little in this data, so hidden balances could matter more for mortgage-style
debt-to-income rules.

## How to run it

```bash
cd BNPL_DefaultRisk_Analysis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py        # about 15-20 minutes; rebuilds every result and chart
```

To rebuild the report after re-running (needs Node.js and `npm install docx`):

```bash
python report/make_numbers.py && node report/build_report.js
```

| Step | Script | What it makes |
|---|---|---|
| 0 | `scripts/00_get_data.py` | downloads `data/raw/cs-training.csv` and checks it is the right file |
| 1 | `scripts/01_data_audit.py` | data-quality numbers (`results/data_audit.json`) |
| 2 | `scripts/02_train_models.py` | trains and compares the models, risk groups, Figure 1 |
| 3 | `scripts/03_hidden_debt_experiment.py` | the hidden-debt test |
| 4 | `scripts/04_robustness_checks.py` | shuffled-label, duplicate and five-split checks |
| 5 | `scripts/05_independent_recheck.py` | independent recheck of every report number |

Code shared by the scripts is in `src/`: `data.py` (cleaning), `models.py` (the models and
their settings), `evaluate.py` (scores), `hidden_debt.py` (the simulation, with a source
for every setting) and `plotting.py`.
