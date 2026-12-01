// Builds report/BNPL_Default_Risk_Report.docx from report/numbers.json and figures/.
//   python report/make_numbers.py && node report/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, BorderStyle, ShadingType, LevelFormat, Footer, PageNumber, HeadingLevel,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const FONT = "Calibri";
const BODY = 22; // 11 pt
const SMALL = 18; // 9 pt

// ---------- helpers ----------
// Inline markup: **bold**, *italic*
function runs(text, opts = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: opts.size || BODY }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: opts.size || BODY }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size: opts.size || BODY }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: opts.size || BODY }));
  return out;
}
const P = (text, o = {}) => new Paragraph({
  children: runs(text, o), alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: { after: o.after ?? 100, before: o.before ?? 0, line: 252 },
});
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (text, ref = "bullets") => new Paragraph({
  numbering: { reference: ref, level: 0 }, children: runs(text),
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 50, line: 252 },
});
const caption = (text) => new Paragraph({
  children: runs(text, { size: SMALL }), alignment: AlignmentType.LEFT, spacing: { before: 40, after: 140 },
});
const tableTitle = (text) => new Paragraph({
  children: runs(text, { size: SMALL }), spacing: { before: 60, after: 40 }, keepNext: true,
});
function figure(file, widthIn, ratio) {
  const data = fs.readFileSync(path.join(ROOT, "figures", file));
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 60, after: 0 }, keepNext: true,
    children: [new ImageRun({ type: "png", data, transformation: { width: widthIn * 96, height: widthIn * 96 * ratio },
      altText: { title: file, description: file, name: file } })],
  });
}
const thin = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const last = rows.length - 1;
  const mk = (txt, i, isHead, rowIdx) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 30, bottom: 30, left: 70, right: 70 },
    shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: "E8EEF6" }
      : (opts.highlightRow === rowIdx ? { type: ShadingType.CLEAR, color: "auto", fill: "F3F8F1" } : undefined),
    borders: { top: isHead ? thin : none, bottom: thin, left: none, right: none },
    children: [new Paragraph({
      alignment: i === 0 || (opts.leftCols || []).includes(i) ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(isHead ? `**${txt}**` : txt, { size: SMALL }), spacing: { after: 0 },
      keepNext: isHead || rowIdx !== last, // keep the whole table on one page
    })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => mk(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => mk(c, i, false, ri)) }))],
  });
}

// ---------- content ----------
const t2 = N.table2;
const shortName = { "Logistic Regression": "Logistic regression (LR)", "Decision Tree": "Decision tree (DT)",
  "Random Forest": "**Random forest (RF)**", "SVM (RBF)": "SVM, RBF kernel*", "Gradient Boosting (benchmark)": "Gradient boosting (benchmark)" };
const viewName = { "Full information": "Full information", "A: Hidden BNPL debt": "A: BNPL balances + stacked loans hidden",
  "B: Hidden BNPL debt + lates": "B: A + half of BNPL users’ 30–89 day lates hidden",
  "C: No credit file": "C: No credit file (application data only)" };

const children = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Predicting Loan Default Risk When Borrowers Have Hidden, Unreported Debt", bold: true, font: FONT, size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 },
    children: runs("Nansu Baniya · Aarya Poudel · Krishna Khanal", { size: 21 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: runs("DTSC 3010 Final Project Report · University of North Texas · December 2026", { size: 19 }) }),

  H1("1. Introduction"),
  P(`Buy Now, Pay Later (BNPL) loans split a purchase into interest-free installments. Federal Reserve staff estimate that providers issued about $156.7 billion of BNPL credit in 2025 (Acree et al., 2026), yet most “pay in 4” loans are still not reported to the credit bureaus (Board of Governors, 2026). A lender may therefore see neither all of a borrower’s debts nor how they were repaid. More than one in five consumers with a credit record used BNPL in 2022, disproportionately those already carrying high card balances (CFPB, 2025a). In a 2026 survey, 47% of users had paid a BNPL loan late in the past year, up from 34% in 2024, and 63% had held several at once (Schulz, 2026). The industry response has been slow: Affirm began reporting all its loans to Experian in 2025 (Affirm, 2025) and FICO released BNPL-aware scores (Axios, 2025), but most providers still do not report. A related gap is applicants with little or no history: in 2020, 25.3 million U.S. adults had a credit record too thin or stale to be scored (CFPB, 2025b).`),
  P(`We ask: **(1)** which of four classifiers (logistic regression, decision tree, random forest, SVM) best predicts serious delinquency, and **(2)** how much predictive power a lender loses when BNPL debt and repayment history are invisible, or when there is no credit file at all. Our proposal planned to add a simulated “number of BNPL loans” column. We dropped that design because a column generated from existing features adds no information, and one generated using the outcome leaks it. Instead, we treat each record as the borrower’s complete picture and hide what a lender would not see (Section 3.3).`),

  H1("2. Dataset Description"),
  P(`We use Kaggle’s *Give Me Some Credit* data (Credit Fusion & Cukierski, 2011): ${N.rows} U.S. borrowers with 10 predictors (revolving utilization, age, counts of 30–59, 60–89 and 90+ day late payments, debt ratio, monthly income, open credit lines and loans, real-estate loans, dependents). The target, *SeriousDlqin2yrs*, marks borrowers who became 90+ days past due within two years: ${N.defaults} (${N.default_rate}), so the classes are heavily imbalanced. Delinquency rises from ${N.late0_dr} for borrowers with no previous 90-day late payment to ${N.late3_dr} for those with three or more. Our audit confirmed every figure in the mid-term presentation and also found the issues in Table 1. **Thin-file** borrowers (at most two open credit lines and no real-estate loan) number ${N.thin_n} (${N.thin_pct}) and default at ${N.thin_dr}, versus ${N.est_dr} for everyone else.`),
  tableTitle("**Table 1.** Data-quality issues found in the audit and how each was handled"),
  table(["Issue", "Rows", "Evidence", "Treatment"], [
    ["Monthly income missing or zero", `${N.inc_missing_or_zero} (${N.inc_missing_or_zero_pct})`, `Missing-income borrowers default *less* (${N.dr_inc_missing} vs ${N.dr_inc_present})`, "Missing flag + median fill"],
    ["DebtRatio holds dollars, not a ratio, when income is missing", `${N.debt_ratio_gt1_incmiss} of the ${N.debt_ratio_gt1} rows with ratio > 1`, `Median ${N.dr_median_missing} vs ${N.dr_median_present}`, "Split into debt ratio + monthly debt amount"],
    ["Late-payment codes 96 / 98", N.late_codes, `Placeholder rows; ${N.late_codes_dr} default`, "Flag kept; fake counts set missing"],
    ["Utilization above 10× the limit", N.util10, `Default rate ${N.util10_dr}, i.e. the base rate`, "Set missing; values capped at 2"],
    ["Dependents missing; age = 0", `${N.dep_missing} (${N.dep_missing_pct}); 1`, "—", "Set missing; median fill"],
    ["Exact duplicate rows", N.dupes, `${N.dupes_incmiss} lack income: sparse, plausibly distinct people`, "Kept"],
  ], [2700, 1700, 2900, 2060], { leftCols: [2, 3] }),

  H1("3. Methodology"),
  H2("3.1 Preparation and evaluation"),
  P(`We split the data 80/20 into training (120,000) and test (30,000) sets, stratified on the target. Every step that learns from data (median imputation; log transform and scaling for LR and SVM) sits inside a scikit-learn pipeline fitted on the training set only, so no test information leaks into training. Each model weights classes inversely to their frequency, and its decision threshold maximizes F1 on out-of-fold *training* predictions. Hyper-parameters were tuned by 3-fold stratified cross-validation on ROC-AUC, and the test set was used only once. We report ROC-AUC with 95% bootstrap intervals; PR-AUC, which suits a 6.7% positive rate; the Kolmogorov–Smirnov (KS) statistic used in bank scorecards; and precision, recall and F1. Model gaps are tested with a paired bootstrap, and permutation importance shows which features each model uses.`),
  H2("3.2 Models"),
  bullet(`**Logistic regression (LR)** models the log-odds of default as a weighted sum of features. It is the standard bank scorecard because each coefficient maps to a denial reason. Regularization C ∈ {0.01, 0.1, 1, 10}; selected C = ${N.params_LR.C}.`),
  bullet(`**Decision tree (DT)** splits borrowers with if–then rules on one feature at a time. Depth ∈ {4, 6, 8, 10}, minimum leaf ∈ {50, 200, 500}; selected depth ${N.params_DT.max_depth}, leaf ${N.params_DT.min_samples_leaf}.`),
  bullet(`**Random forest (RF)** averages ${N.params_RF.n_estimators} trees, each grown on a bootstrap sample with a random subset of features at every split, which reduces a single tree’s variance. Depth ∈ {8, 12, 16}, minimum leaf ∈ {20, 50}; selected ${N.params_RF.max_depth} and ${N.params_RF.min_samples_leaf}.`),
  bullet(`**Support vector machine (SVM)** finds the maximum-margin boundary between classes after an RBF kernel maps features into a higher-dimensional space. Kernel-SVM training cost grows roughly with the square of the sample size, so it was trained on a stratified 25,000-row subsample. C ∈ {0.3, 1, 3}, γ ∈ {scale, 0.03}; selected C = ${N.params_SVM.C}, γ = ${N.params_SVM.gamma}.`),
  bullet(`As an industry **benchmark** only, histogram gradient boosting (GB), the model family (XGBoost/LightGBM) used in FinRegLab’s (2025) underwriting study.`),
  H2("3.3 Hidden-debt experiment"),
  P(`We simulate what a lender sees when part of a record comes from unreported BNPL loans. About 20% of borrowers are made BNPL users (CFPB, 2025a), with the chance rising with card utilization so that borrowers at 75–100% are 2.5 times as likely as those at 10–25% (JPMorganChase Institute, 2026). **View A** hides a random share of each user’s debt averaging 17% (28% under age 25; CFPB, 2025a) and removes 1, 2 or 3 stacked loans from the loan count with probabilities 37%, 38% and 25% (Schulz, 2026). **View B** also hides half of the user’s 30–89 day late payments. That share is our assumption, as no published figure exists; 90+ day delinquencies stay visible because unpaid BNPL debt goes to collections, which are reported. **View C** has no credit file: only age, income, dependents and debt are known. Outcomes are never altered, so any accuracy lost is genuine. Views A and B are run five times each. We evaluate a model retrained on the partial view and a *stale* model trained on complete data but scoring applicants whose BNPL activity is hidden. The business metric is the share of eventual defaulters caught when the riskiest 15% of applicants are flagged for decline or review.`),

  H1("4. Result Analysis"),
  H2("4.1 Model comparison"),
  tableTitle("**Table 2.** Test-set performance (30,000 borrowers, 2,005 defaulters). Precision, recall and F1 at each model’s F1-optimal training threshold."),
  table(["Model", "ROC-AUC [95% CI]", "PR-AUC", "KS", "Precision", "Recall", "F1", "Fit (s)"],
    t2.map((r) => [shortName[r.model], r.auc, r.pr, r.ks, r.p, r.r, r.f1, r.fit]),
    [2860, 2000, 760, 700, 900, 760, 680, 700], { highlightRow: 2 }),
  caption("*SVM trained on a 25,000-row stratified subsample. Fit times measured on a 2-core cloud machine."),
  P(`**Random forest is the best of the four course models** (AUC ${N.RF_auc}, KS ${N.RF_ks}). The paired bootstrap shows its edge is small but real: ${N.diff_RF_LR} AUC over LR (95% CI ${N.diff_RF_LR_ci}), ${N.diff_RF_DT} over DT and ${N.diff_RF_SVM} over SVM. The gradient-boosting benchmark adds only ${N.diff_GB_RF} more. In Lessmann et al.’s (2015) benchmark on this same dataset, LR scored 0.693 against RF’s 0.864. Our much smaller gap comes from cleaning: once the DebtRatio and late-code errors are fixed and skewed features are log-transformed, a transparent LR nearly matches the ensembles. This fits FinRegLab’s (2025) finding that machine learning added up to 2% accuracy. The **SVM is the weakest**, for three reasons: its top-scored borrowers are less often real defaulters (PR-AUC ${N.SVM_pr}; Figure 1b), it could use only a fifth of the training data, and it was the slowest to fit. This is why kernel SVMs are rarely used in large-scale credit scoring. At their thresholds, the models flag 8–9% of applicants (SVM ${N.SVM_flag}) and catch about half of all defaulters at roughly 40% precision.`),
  figure("roc_pr_curves.png", 6.4, 3.7 / 10),
  caption("**Figure 1.** (a) ROC and (b) precision–recall curves on the test set. Dashed lines show random guessing and the 6.7% base rate."),
  P(`LR and RF agree on what matters. In permutation importance, revolving utilization (AUC drop ${N.imp_util_rf} RF / ${N.imp_util_lr} LR) and the three late-payment counts (${N.imp_late_min}–${N.imp_late_max} each) dominate, while debt ratio, income and monthly debt each contribute under ${N.imp_debt_max}. **How a borrower has repaid matters far more than how much they owe.** RF scores also sort borrowers into usable risk tiers: the lowest-risk 60% default at ${N.band_dr[0]}, the next 25% at ${N.band_dr[1]}, the next 10% at ${N.band_dr[2]} and the riskiest 5% at ${N.band_dr[3]}. The riskiest 15% hold ${N.top15_share} of all defaulters. Thin-file borrowers are ranked almost as well as everyone else (RF AUC ${N.thin_auc_rf} vs ${N.est_auc_rf}) because they still have late-payment records, so the problem is a missing file rather than a short one.`),

  H2("4.2 Hidden-debt experiment"),
  tableTitle("**Table 3.** What the lender can see vs. performance. Random forest, with logistic regression in parentheses; views A–B are means of 5 runs."),
  table(["Lender’s view", "ROC-AUC", "All defaulters caught (riskiest 15%)", "BNPL-user defaulters caught: full → partial view (RF)", "Slip past cutoff, stale model"],
    N.table3.map((r) => [viewName[r.view], r.auc, r.cap, r.bnpl, r.slip]),
    [3060, 1350, 1650, 1900, 1400]),
  caption("“Slip past cutoff” = share of BNPL users who later default and who would have been flagged with full information but are not flagged once their BNPL activity is hidden."),
  figure("hidden_debt.png", 6.4, 3.5 / 10),
  caption("**Figure 2.** Accuracy and defaulters caught as the lender’s view shrinks (models retrained on each view; error bars = 1 SD over 5 runs)."),
  P(`**Hiding BNPL balances and stacked loans (view A) changes almost nothing**: AUC moves by ${N.A_auc_change}. Like real users, simulated BNPL users skew toward high utilization, which stays visible (their default rate is ${N.bnpl_dr} vs 6.7%), so the model already treats them as riskier. **Hiding BNPL late payments (view B) costs little overall but hurts the borrowers affected.** AUC falls by only ${N.B_auc_change}, yet the share of BNPL-user defaulters caught drops from ${N.B_bnpl_full} to ${N.B_bnpl_retrained} even after retraining. A stale model does worse still: its average risk score for BNPL users falls ${N.B_score_drop}, and ${N.B_slip_rf} of BNPL users who later default (${N.B_slip_lr} with LR) slip below the review cutoff. **Losing the credit file entirely (view C) is a far bigger problem.** AUC falls to ${N.C_auc_rf} (LR ${N.C_auc_lr}) and the share of defaulters caught halves, from ${N.full_cap_rf} to ${N.C_cap_rf}.`),

  H1("5. Conclusion"),
  P(`Random forest is the most accurate of the four models (AUC ${N.RF_auc}). Logistic regression is within ${N.diff_RF_LR.replace("+", "")} and far easier to explain, and the SVM is both the slowest and the weakest. The thread connecting our results to the research is that **lenders are missing repayment behavior, not debt amounts**. BNPL users already stand out through high utilization (CFPB, 2025a), so hiding their balances barely mattered. Hiding their late payments let up to one in ten future defaulters through, and having no history at all halved detection. The industry’s two main fixes target this directly: BNPL payment reporting with BNPL-aware scores (Affirm, 2025; Axios, 2025), and cash-flow data for applicants without a file, which improved accuracy and access in FinRegLab’s (2025) study. Our results support four practices:`),
  bullet(`**Explainable champion, ML challenger.** Use LR to generate the specific denial reasons that ECOA requires even when complex models are used (CFPB, 2022), and RF to rank applicants.`, "numbers"),
  bullet(`**Decide in tiers.** Approve the lowest-risk 60% (${N.band_dr[0]} default), review the middle bands, and decline or request more data for the riskiest 5% (${N.band_dr[3]} default).`, "numbers"),
  bullet(`**Treat no-file applicants as their own segment.** A bureau-style model cannot sort them (AUC ${N.C_auc_rf}), so start them on small limits that grow with on-time payment, the “low and slow” approach BNPL firms already use (Board of Governors, 2026), and add cash-flow data with consent.`, "numbers"),
  bullet(`**Retrain as BNPL reporting changes.** A model built on complete data under-rates BNPL users once their lates are hidden, so monitor score drift by segment.`, "numbers"),
  P(`**Limitations.** The data date from around 2011 and contain no real BNPL loans, so views A–B rest on survey-based parameters plus our assumed 50% hidden-late share. Debt amounts are weak predictors here, so hidden balances may matter more for affordability rules such as mortgage debt-to-income limits. Class-weighted scores need calibration before use as default probabilities, and fairness could not be tested because age is the only protected attribute. A natural next step is the Home Credit dataset, which includes point-of-sale installment loans and alternative data.`, { before: 60 }),

  H1("References"),
];

const refs = [
  "Acree, N. R., Barnes, K., Bruce, A., & Hannon, S. M. (2026, June 5). *“Buy Now, Pay Later” beyond “Pay in 4”: A comprehensive product overview* (FEDS Notes). Board of Governors of the Federal Reserve System. https://www.federalreserve.gov/econres/notes/feds-notes/buy-now-pay-later-beyond-pay-in-4-a-comprehensive-product-overview-20260605.html",
  "Affirm Holdings. (2025, March 19). *Affirm expands credit reporting with Experian to include all pay-over-time products* [Press release]. Business Wire. https://www.businesswire.com/news/home/20250319542289/en",
  "Axios. (2025, June 23). *FICO to incorporate buy-now-pay-later loans into credit scores.* https://www.axios.com/2025/06/23/fico-credit-scores-bnpl-buy-now-pay-later",
  "Board of Governors of the Federal Reserve System. (2026, August). What is buy now, pay later? *Consumer & Community Context, 7*(1). https://www.federalreserve.gov/publications/2026-august-consumer-community-context.htm",
  "Consumer Financial Protection Bureau. (2022). *Circular 2022-03: Adverse action notification requirements in connection with credit decisions based on complex algorithms.* https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/",
  "Consumer Financial Protection Bureau. (2025a, January). *Consumer use of buy now, pay later and other unsecured debt.* https://files.consumerfinance.gov/f/documents/cfpb_BNPL_Report_2025_01.pdf",
  "Consumer Financial Protection Bureau. (2025b, June). *Technical correction and update to the CFPB’s credit invisibles estimate.* https://files.consumerfinance.gov/f/documents/cfpb_update-credit-invisibles-estimate_2025-06.pdf",
  "Credit Fusion, & Cukierski, W. (2011). *Give me some credit* [Data set]. Kaggle. https://www.kaggle.com/c/GiveMeSomeCredit",
  "FinRegLab. (2025). *Advancing the credit ecosystem: Machine learning & cash flow data in consumer underwriting* [Fact sheet]. https://finreglab.org/wp-content/uploads/2025/06/FinRegLab_07-01-2025_Advancing-the-Credit-Ecosystem-Factsheet.pdf",
  "JPMorganChase Institute. (2026, March 3). *Convenience or liquidity valve? Buy now, pay later and homeowner balance sheets.* https://www.jpmorganchase.com/institute/all-topics/housing/convenience-or-liquidity-valve-buy-now-pay-later",
  "Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research, 247*(1), 124–136. https://doi.org/10.1016/j.ejor.2015.05.030",
  "Schulz, M. (2026, November 17). *BNPL tracker: Nearly half of BNPL users have paid late in the past year, up for a second straight year.* LendingTree. https://www.lendingtree.com/personal/buy-now-pay-later-loan-statistics/",
];
for (const r of refs) {
  children.push(new Paragraph({ children: runs(r, { size: SMALL }), alignment: AlignmentType.LEFT,
    indent: { left: 360, hanging: 360 }, spacing: { after: 30, line: 240 } }));
}

const doc = new Document({
  creator: "Nansu Baniya, Aarya Poudel, Krishna Khanal",
  title: "Predicting Loan Default Risk When Borrowers Have Hidden, Unreported Debt",
  styles: {
    default: { document: { run: { font: FONT, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, color: "2E5496" },
        paragraph: { spacing: { before: 100, after: 50 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 360, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "666666" })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "BNPL_Default_Risk_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
