// Builds report/BNPL_Default_Risk_Report.docx from report/numbers.json and figures/.
//   python report/make_numbers.py && node report/build_report.js
// Every number in the text comes from numbers.json, which is built from results/.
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
// Inline markup: **bold** (used only in labels and table headers), *italic*
function runs(text, opts = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  const size = opts.size || BODY;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size }));
  return out;
}
const P = (text, o = {}) => new Paragraph({
  children: runs(text, o), alignment: o.align || AlignmentType.LEFT,
  spacing: { after: o.after ?? 100, before: o.before ?? 0, line: 252 },
});
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const item = (text, ref = "bullets") => new Paragraph({
  numbering: { reference: ref, level: 0 }, children: runs(text),
  alignment: AlignmentType.LEFT, spacing: { after: 50, line: 252 },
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
      : (opts.highlightRow === rowIdx ? { type: ShadingType.CLEAR, color: "auto", fill: "EAF6EF" } : undefined),
    borders: { top: isHead ? thin : none, bottom: thin, left: none, right: none },
    children: [new Paragraph({
      alignment: i === 0 || (opts.leftCols || []).includes(i) ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(isHead ? `**${txt}**` : txt, { size: SMALL }), spacing: { after: 0 },
      keepNext: !opts.allowSplit && (isHead || rowIdx !== last), // keep short tables on one page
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
const name2 = { "Logistic Regression": "Logistic regression", "Decision Tree": "Decision tree",
  "Random Forest": "**Random forest (final model)**", "SVM (RBF)": "Support vector machine*",
  "Gradient Boosting (benchmark)": "Gradient boosting (outside reference)" };
const view3 = { "Full information": "Full information", "A: Hidden BNPL debt": "A: BNPL debt and loan count hidden",
  "B: Hidden BNPL debt + lates": "B: A, plus half of BNPL users’ 30–89 day late payments hidden",
  "C: No credit file": "C: No credit file (application facts only)" };
const t3rf = (r) => r.auc.split(" ")[0];
const t3cap = (r) => r.cap.split(" ")[0];
const slipRF = (r) => (r.slip === "—" ? "—" : r.slip.split(" ")[0]);

const children = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Predicting Loan Default Risk When Borrowers Have Hidden, Unreported Debt", bold: true, font: FONT, size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 },
    children: runs("Nansu Baniya · Aarya Poudel · Krishna Khanal", { size: 21 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
    children: runs("DTSC 3010 Final Project Report · University of North Texas · December 2026", { size: 19 }) }),

  H1("1. Introduction"),
  P(`Our goal was to build a model that predicts which loan applicants are likely to fall seriously behind on their payments, using only what a lender normally has: an application and a credit report. We also wanted to know how well it holds up when part of the borrower’s picture is missing.`),
  P(`One growing source of missing information is Buy Now, Pay Later (BNPL) loans, which split a purchase into a few interest-free payments. Providers issued about $156.7 billion of BNPL credit in 2025 (Acree et al., 2026), but most BNPL lenders do not report these loans to the credit bureaus (Board of Governors, 2026), so a lender can miss some of an applicant’s debts and late payments. BNPL users also tend to be stretched: in 2022, 21% of consumers with a credit record used BNPL, and on average they were using 60–66% of their card limits, against 34% for non-users (CFPB, 2025a). In 2026, 47% of BNPL users said they had paid late in the past year, up from 34% in 2024 (Schulz, 2026). A second gap is thin or missing credit history: in 2020, 2.7% of U.S. adults had no credit record and another 9.8% had one too thin or old to score (CFPB, 2025b).`),
  P(`We answer three questions. (1) Which of the four methods we studied (logistic regression, decision tree, random forest, support vector machine) predicts best? This comparison is how we chose our final model. (2) How much accuracy does a lender lose when BNPL debt and late payments are hidden? (3) How well can anyone predict for an applicant with no credit file? Our proposal planned to add a made-up “number of BNPL loans” column. We dropped it: a column built from the other columns tells the model nothing new, and one built from the answer would let the model cheat. Section 3.3 explains what we did instead.`),

  H1("2. Dataset Description"),
  P(`We used the *Give Me Some Credit* dataset from Kaggle (Credit Fusion & Cukierski, 2011). It describes ${N.rows} past borrowers with 10 facts each: age, monthly income, number of dependents, debt ratio (monthly debt payments divided by monthly income), credit utilization (the share of their credit card and personal credit-line limits in use), number of open loans and credit lines, number of real-estate loans, and how many times they had been 30–59, 60–89 and 90 or more days late on a payment. The outcome we predict is whether the person became 90 or more days late within the next two years; we call this defaulting. Only ${N.defaults} people (${N.default_rate}) defaulted, and rare cases are harder to find.`),
  P(`Past lateness is the clearest warning sign: ${N.late0_dr} of people with no earlier 90-day late payment defaulted, against ${N.late3_dr} of people with three or more. Re-checking our mid-term numbers against the raw file confirmed all of them and turned up the problems in Table 1, which we fixed before modeling. Thin-file borrowers (two or fewer open credit lines and no real-estate loan) number ${N.thin_n} (${N.thin_pct}); ${N.thin_dr} of them defaulted, about twice the ${N.est_dr} rate of everyone else.`),
  tableTitle("**Table 1.** Problems found in the data and how we handled them"),
  table(["Problem", "Rows", "What we found", "What we did"], [
    ["Monthly income missing or zero", `${N.inc_missing_or_zero} (${N.inc_missing_or_zero_pct})`, `They defaulted *less* (${N.dr_inc_missing} vs ${N.dr_inc_present}), so the gap itself tells us something`, "Added a yes/no “income missing” column; filled with the median"],
    ["Debt ratio is a dollar amount when income is missing", `${N.debt_ratio_gt1_incmiss} of ${N.debt_ratio_gt1} rows above 1`, `Typical value ${N.dr_median_missing}, vs ${N.dr_median_present} for everyone else`, "Split into a debt ratio and a monthly debt amount"],
    ["Late-payment counts of 96 or 98", N.late_codes, `Codes, not counts; ${N.late_codes_dr} defaulted`, "Kept a yes/no flag; counts set to unknown"],
    ["Card utilization over 10\u00d7 the limit", N.util10, `${N.util10_dr} defaulted (about average), so likely errors`, "Set to unknown; others capped at 2\u00d7"],
    ["Dependents missing; one age of 0", `${N.dep_missing}; 1`, "—", "Set to unknown; filled with the median"],
    ["Exact duplicate rows", N.dupes, `${N.dupes_incmiss} have no income: sparse records`, `Kept; the ${N.dupes_in_both} in both training and test data changed nothing`],
  ], [2700, 1550, 2610, 2500], { leftCols: [2, 3], allowSplit: true }),

  H1("3. Methodology"),
  H2("3.1 Training and testing"),
  P(`We split the borrowers at random into a training set of 120,000 people, used to build the models, and a test set of 30,000 that the models never saw while being built. Steps that learn from data, such as filling gaps with the median, used the training set only, so nothing from the test set leaked in. Because defaulters are rare, each model gave them extra weight during training. Each method has a few settings, such as how deep a tree may grow; we chose them by 3-fold cross-validation (train on two thirds of the training set, check on the last third, rotate three times, keep the best average).`),
  P(`Our main score is AUC: the chance that, given one person who defaulted and one who did not, the model gives the defaulter the higher risk score. An AUC of 0.5 is a coin flip and 1.0 is perfect. We also report precision (of the people the model flags, the share who really defaulted), recall (of the people who defaulted, the share the model flagged) and the share of all defaulters caught if a lender reviews the 15% of applicants the model rates riskiest.`),
  H2("3.2 The models"),
  item(`Logistic regression gives each fact a learned weight, adds them up and turns the total into a probability. Each weight shows how a fact raises or lowers risk, which is why banks use it widely (regularization C = ${N.params_LR.C}).`),
  item(`A decision tree asks a chain of yes/no questions, such as “has this person been 90 days late before?”, and ends in a group with a known default rate (depth ${N.params_DT.max_depth}, at least ${N.params_DT.min_samples_leaf} people per group).`),
  item(`A random forest grows ${N.params_RF.n_estimators} decision trees, each on a different random sample of borrowers and facts, and averages their answers to cancel out single-tree mistakes (depth ${N.params_RF.max_depth}, at least ${N.params_RF.min_samples_leaf} people per group).`),
  item(`A support vector machine (SVM) finds the boundary that separates defaulters from non-defaulters by the widest margin; its RBF kernel lets that boundary curve. Training time grows roughly with the square of the number of people, so it used 25,000 random training borrowers (C = ${N.params_SVM.C}, gamma = ${N.params_SVM.gamma}).`),
  item(`As an outside reference only, we also ran gradient boosting, another tree-based method that we did not cover in class.`),
  H2("3.3 The hidden-debt test"),
  P(`We treated each record as the borrower’s full financial picture and removed what a lender would not see if part of it came from BNPL loans. The outcomes stayed real, so any drop in accuracy comes only from the hidden information. Settings come from published figures:`),
  item(`About 20% of borrowers were marked as BNPL users, close to the 21% found by the CFPB (2025a). Following Federal Reserve research cited by Wheat et al. (2026), people using 75–100% of their card limits were made about 2.5 times as likely to be users as people using 10–25%.`),
  item(`View A hides part of each user’s debt: 17% on average, or 28% for users under 25, which is the share of unsecured debt that BNPL makes up for active BNPL borrowers (CFPB, 2025a). We applied this share to the whole debt ratio, which hides more debt than the real figure would. View A also removes 1, 2 or 3 loans from the loan count with chances of 37%, 38% and 25%, because 63% of BNPL users have held more than one BNPL loan at once and 25% have held three or more (Schulz, 2026).`),
  item(`View B also hides half of each user’s 30–89 day late payments. No published figure exists for this share, so it is our assumption. Late payments of 90 days or more stay visible, because an unpaid BNPL loan handed to a debt collector can be reported to the credit bureaus (CFPB, 2024).`),
  item(`View C is an applicant with no credit file. The model sees only age, income, dependents and debt.`),
  P(`Views A and B were repeated five times with different random draws. We tested two kinds of lender: one who retrains the model on the incomplete data, and one who keeps using a model built on complete data, which we call the old model.`, { before: 60 }),

  H1("4. Result Analysis"),
  H2("4.1 Choosing the final model"),
  tableTitle(`**Table 2.** Results on the 30,000 test borrowers. Precision and recall use each model\u2019s own cutoff, which flags ${N.flag_range} of applicants (${N.SVM_flag} for the SVM).`),
  table(["Model", "AUC (95% range)", "Precision", "Recall", "Defaulters caught in riskiest 15%"],
    t2.map((r) => [name2[r.model], `${r.auc_only} (${r.ci})`, r.p_pct, r.r_pct, r.cap]),
    [3300, 1900, 1150, 1150, 1860], { highlightRow: 2 }),
  caption(`*Trained on 25,000 borrowers instead of 120,000 because of its running time.`),
  figure("model_summary.png", 6.4, 3.3 / 10),
  caption("**Figure 1.** (a) AUC of each model on the test data; dots are the scores, lines the 95% ranges, and the axis starts at 0.80. (b) The final model sorts test borrowers into risk groups; the bars show how many in each group defaulted."),
  P(`Random forest predicted best of the four methods we studied (AUC ${N.RF_auc}), so it is our final model. To make sure its lead over logistic regression was not luck, we re-drew the test set 500 times; random forest came out ahead ${N.diff_RF_LR_share === "100%" ? "every time" : "in " + N.diff_RF_LR_share + " of them"}, by ${N.diff_RF_LR.replace("+", "")} on average. Repeating the whole comparison on five other random splits gave the same order every time, with random forest averaging ${N.split_rf_mean}. Gradient boosting, our outside reference, scored only ${N.diff_GB_RF.replace("+", "")} higher. We also tried to break our own results: models trained on randomly shuffled outcomes did no better than a coin flip (logistic regression averaged ${N.shuffle_lr_mean} over 20 tries), so nothing from the test set leaked into training.`),
  P(`In practice the gaps are small. A lender reviewing the riskiest 15% of applicants would catch 64\u201366% of future defaulters whichever model it used (Table 2). AUC still favors random forest because it scores the ranking of every applicant, not just one cutoff. Logistic regression did this well mainly because of the cleaning in Table 1: on the raw columns it scored ${N.raw_lr_auc}, and a large earlier study reported 0.693 for logistic regression on this same dataset, against 0.864 for random forest (Lessmann et al., 2015). The SVM had the lowest AUC (${N.SVM_auc}), learned from only a fifth of the training data, was the slowest to train, and only ${N.SVM_p} of the people it flagged really defaulted.`),
  P(`Figure 1(b) shows what the final model does. Among the 60% of test borrowers it rated safest, ${N.band_dr[0]} defaulted; among the riskiest 5%, ${N.band_dr[3]} did. Random forest and logistic regression rely on the same facts, card utilization and past late payments; debt ratio, income and monthly debt added little. Thin-file borrowers were ranked about as well as everyone else (AUC ${N.thin_auc_rf} vs ${N.est_auc_rf}), probably because ${N.thin_any_late} of them already have a late payment on record.`),

  H2("4.2 What hidden debt costs a lender"),
  tableTitle("**Table 3.** Random forest results for each view (views A and B are averages of five runs)"),
  table(["What the lender can see", "AUC", "Defaulters caught in riskiest 15%", "BNPL users who later defaulted: share caught, full view → this view", "Future defaulters among BNPL users missed by the old model"],
    N.table3.map((r) => [view3[r.view], t3rf(r), t3cap(r), r.bnpl, slipRF(r)]),
    [3000, 900, 1700, 2000, 1760]),
  caption("The last column counts BNPL users who later defaulted and whom the old model would have flagged with complete data, but missed once their BNPL activity was hidden."),
  P(`Hiding BNPL balances and loan counts (view A) changed almost nothing: AUC moved by ${N.A_auc_change}. Like real users, the simulated BNPL users skew toward high card utilization, which stays visible, so the model already rated them as riskier (${N.bnpl_dr} of them defaulted, against 6.7% overall). Hiding their late payments (view B) lowered AUC by only ${N.B_auc_change}, but it hurt the people it affected. The retrained model caught ${N.B_bnpl_retrained} of the BNPL users who later defaulted, against ${N.B_bnpl_full} with the full view. The old model did worse: ${N.B_slip_rf} of the BNPL users who later defaulted would have been flagged with complete data but were missed (${N.B_slip_lr} with logistic regression). Losing the credit file entirely (view C) was a far bigger problem. AUC fell to ${N.C_auc_rf}, and the share of defaulters caught in the riskiest 15% fell by half, from ${N.full_cap_rf} to ${N.C_cap_rf}.`),

  H1("5. Conclusion"),
  P(`Our final model is a random forest. On 30,000 borrowers it had never seen, it gave the higher risk score to the defaulter in ${(parseFloat(N.RF_auc) * 100).toFixed(1)}% of defaulter/non-defaulter pairs, and the 15% of applicants it rated riskiest included ${N.top15_share} of everyone who later defaulted. Logistic regression came very close and is easier to explain, which matters because U.S. law requires a lender who turns someone down to give specific reasons, even when the decision comes from a complex model (CFPB, 2022).`),
  P(`The hidden-debt test gives one main finding: a lender loses little when it cannot see how much BNPL debt someone owes, more when it cannot see whether they paid on time, and the most when there is no credit history at all. That fits where the industry is moving: Affirm began reporting pay-in-4 loans to Experian in April 2025 (Affirm, 2025), and FICO announced credit scores that include BNPL data (Axios, 2025). Our results suggest four steps for a lender:`),
  item(`Sort applicants into risk groups instead of making one yes/no call: approve the safest 60% (${N.band_dr[0]} defaulted), review the middle groups, and decline or ask for more information in the riskiest 5% (${N.band_dr[3]} defaulted).`, "numbers"),
  item(`Handle applicants with no credit file separately, because the model can barely sort them (AUC ${N.C_auc_rf}). Start them on small limits that grow with on-time payments, the “low and slow” approach BNPL firms already use (Board of Governors, 2026). Bank-account (cash-flow) data may help, though FinRegLab (2025) could not yet measure its effect on people with no credit history.`, "numbers"),
  item(`Keep a logistic regression next to the random forest to produce the denial reasons the law requires.`, "numbers"),
  item(`Retrain the model as BNPL reporting changes, since a model built on complete data misses more defaulters once their late payments are hidden.`, "numbers"),
  P(`*Limitations.* The dataset has no real BNPL loans, so views A and B rest on survey figures plus one assumption (half of late payments hidden). The data were released in 2011, before BNPL became common. Debt amounts predicted little here, so hidden balances may matter more for decisions built on debt-to-income limits, such as mortgages. The model’s scores rank people well but are not exact probabilities of default, and we could not test fairness because age is the only personal characteristic in the data. A natural next step is the Home Credit dataset, which includes store installment loans and borrowers with little credit history.`, { before: 60 }),

  H1("References"),
];

const refs = [
  "Acree, N. R., Barnes, K., Bruce, A., & Hannon, S. M. (2026, June 5). *“Buy Now, Pay Later” beyond “Pay in 4”: A comprehensive product overview* (FEDS Notes). Board of Governors of the Federal Reserve System. https://www.federalreserve.gov/econres/notes/feds-notes/buy-now-pay-later-beyond-pay-in-4-a-comprehensive-product-overview-20260605.html",
  "Affirm Holdings. (2025, March 19). *Affirm expands credit reporting with Experian to include all pay-over-time products* [Press release]. Business Wire. https://www.businesswire.com/news/home/20250319542289/en",
  "Axios. (2025, June 23). *FICO to incorporate buy-now-pay-later loans into credit scores.* https://www.axios.com/2025/06/23/fico-credit-scores-bnpl-buy-now-pay-later",
  "Board of Governors of the Federal Reserve System. (2026, August). *Consumer & Community Context – August 2026.* https://www.federalreserve.gov/publications/2026-august-consumer-community-context.htm",
  "Consumer Financial Protection Bureau. (2022, May 26). *Consumer Financial Protection Circular 2022-03: Adverse action notification requirements in connection with credit decisions based on complex algorithms.* https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/",
  "Consumer Financial Protection Bureau. (2024, September 4). *Will a Buy Now, Pay Later (BNPL) loan impact my credit scores?* Ask CFPB. https://www.consumerfinance.gov/ask-cfpb/will-a-buy-now-pay-later-bnpl-loan-impact-my-credit-scores-en-2117/",
  "Consumer Financial Protection Bureau. (2025a, January). *Consumer use of Buy Now, Pay Later and other unsecured debt.* https://files.consumerfinance.gov/f/documents/cfpb_BNPL_Report_2025_01.pdf",
  "Consumer Financial Protection Bureau. (2025b, June). *Technical correction and update to the CFPB’s credit invisibles estimate.* https://files.consumerfinance.gov/f/documents/cfpb_update-credit-invisibles-estimate_2025-06.pdf",
  "Credit Fusion, & Cukierski, W. (2011). *Give me some credit* [Data set]. Kaggle. https://www.kaggle.com/c/GiveMeSomeCredit",
  "FinRegLab. (2025). *Advancing the credit ecosystem: Machine learning & cash flow data in consumer underwriting* [Fact sheet]. https://finreglab.org/wp-content/uploads/2025/06/FinRegLab_07-01-2025_Advancing-the-Credit-Ecosystem-Factsheet.pdf",
  "Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research, 247*(1), 124–136. https://doi.org/10.1016/j.ejor.2015.05.030",
  "Schulz, M. (2026, November 17). *BNPL tracker: Nearly half of BNPL users have paid late in the past year, up for a second straight year.* LendingTree. https://www.lendingtree.com/personal/buy-now-pay-later-loan-statistics/",
  "Wheat, C., Henry-Nickie, M., Kim, S., Neal, M., & Francisco, A. (2026, March 3). *Convenience or liquidity valve? Buy Now, Pay Later and homeowner balance sheets.* JPMorganChase Institute. https://www.jpmorganchase.com/institute/all-topics/housing/convenience-or-liquidity-valve-buy-now-pay-later",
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
