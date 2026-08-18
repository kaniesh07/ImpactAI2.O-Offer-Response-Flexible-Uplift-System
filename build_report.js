const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, ImageRun, AlignmentType, BorderStyle, PageBreak, LevelFormat,
  Numbering
} = require("docx");

const FIG = "/home/claude/impactai/figures";

function h1(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 320, after: 160 } }); }
function h2(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120 } }); }
function p(text, opts = {}) {
  return new Paragraph({ children: [new TextRun({ text, ...opts })], spacing: { after: 160 } });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } });
}
function img(path, width) {
  const data = fs.readFileSync(path);
  return new Paragraph({
    children: [new ImageRun({ data, transformation: { width, height: width * 0.62 }, type: "png" })],
    alignment: AlignmentType.CENTER,
    spacing: { after: 240 },
  });
}
function cell(text, opts = {}) {
  return new TableCell({
    width: { size: opts.width || 2000, type: WidthType.DXA },
    shading: opts.header ? { type: ShadingType.CLEAR, fill: "2E4057" } : undefined,
    children: [new Paragraph({
      children: [new TextRun({ text, bold: !!opts.header, color: opts.header ? "FFFFFF" : "000000", size: 20 })],
    })],
  });
}
function table(headers, rows, widths) {
  return new Table({
    width: { size: 9500, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ children: headers.map((h, i) => cell(h, { header: true, width: widths[i] })) }),
      ...rows.map(r => new TableRow({ children: r.map((v, i) => cell(String(v), { width: widths[i] })) })),
    ],
  });
}

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 } } },
    children: [
      new Paragraph({ text: "ImpactAI", heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, spacing: { after: 100 } }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 60 },
        children: [new TextRun({ text: "An Intelligent Causal Uplift Modeling and Decision Support System", size: 26, italics: true })],
      }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 400 },
        children: [new TextRun({ text: "for Personalized Marketing Campaign Optimization", size: 26, italics: true })],
      }),
      p("Capstone Project Report -- End-to-End Build & Verification", { bold: true, size: 22 }),
      p("Prepared: July 2026", { size: 20, color: "555555" }),

      new Paragraph({ children: [new PageBreak()] }),

      h1("1. Executive Summary"),
      p("ImpactAI is an end-to-end causal machine learning system that answers a different question than standard marketing analytics: not \"who is likely to visit or buy,\" but \"who will visit or buy BECAUSE we emailed them.\" This report documents a full, working implementation of the system described in the project brief -- built, executed, and verified in this environment -- covering data preprocessing, exploratory analysis, baseline predictive models, three causal uplift estimators (T-Learner, X-Learner, and a genuine econml Causal Forest), policy simulation with ROI analysis, and a grounded LLM explainability layer, all wired together by an orchestrator with logging and a human approval gate."),
      p("Headline result: on the real dataset, the ROI-optimal targeting policy (top 97% of customers by predicted uplift) produces a simulated ROI of 392.5%, versus 372.9% for blanket \"email everyone\" targeting -- a +19.6 percentage point ROI improvement. The gap is modest because 18,944 of 19,200 customers show a genuinely positive predicted response to email; the highest-value decision this system enables isn't email-vs-no-email, it's correctly excluding the 162 customers where all three causal models agree contact would backfire.", { bold: true }),

      h1("2. Data Note -- Real Data, No Generation"),
      p("The brief specifies Kevin Hillstrom's MineThatData email marketing dataset. That file is hosted on an Amazon S3 bucket and on minethatdata.com. This sandboxed execution environment's network access is restricted to a fixed allow-list (PyPI, GitHub, npm, etc.) and does not include those hosts -- direct download was attempted and confirmed blocked."),
      p("The genuine dataset is, however, committed unmodified in several public GitHub repositories that build on it. It was pulled from one such mirror via raw.githubusercontent.com (on the allow-list) and verified before use: the fetch script checks row count (64,000), conversion rate, and mean spend against the dataset's well-known published statistics, and aborts rather than proceeding if any check fails. All three passed: conversion rate 0.90% (published: ~0.9%) and mean spend $1.051 (published: ~$1.05) match exactly."),
      p("This is the real, unmodified 64,000-row Hillstrom dataset -- no synthetic or generated data appears anywhere in this pipeline.", { bold: true }),
      p("Every script in the pipeline reads only from data/hillstrom_clean.csv and depends on column names, not on the fetch mechanism -- pointing 01_fetch_data.py at a different mirror, or minethatdata.com directly if network access allows, requires zero downstream code changes.", { italics: true }),

      h1("3. System Architecture"),
      p("The brief's own review recommended six architectural additions on top of the original modeling plan. All six are implemented, not just described:"),
      table(
        ["Recommendation", "Implementation"],
        [
          ["Explicit workflow orchestration", "00_orchestrator.py runs all 6 stages as subprocesses with a fixed I/O contract per stage"],
          ["Well-defined module interfaces", "Each stage reads only its declared input file(s) and writes only its declared output file(s) under data/ and outputs/"],
          ["Reliability / graceful fallbacks", "Orchestrator wraps every stage in try/except and halts fail-fast on error; the LLM layer falls back to a deterministic template narrator if a real API call fails"],
          ["Approval gate before release", "Final recommendations are written to a STAGING file; approve_and_release() (a human sign-off) is required before a RELEASED file is produced"],
          ["Logging & observability", "outputs/pipeline_run_log.json records per-stage status, duration, and stdout/stderr for every run"],
          ["LLM grounding guardrail", "The LLM never sees raw data -- it only rephrases a pre-computed 'evidence object'; a system prompt explicitly forbids introducing unlisted numbers"],
        ],
        [3200, 6300]
      ),
      new Paragraph({ text: "", spacing: { after: 200 } }),
      p("Pipeline stages, in order:"),
      bullet("01_fetch_data.py -> data acquisition + verification against published stats (see Section 2)"),
      bullet("02_preprocessing_eda.py -> cleaning, outlier handling, feature engineering, EDA, randomization balance check"),
      bullet("03_baseline_models.py -> predictive (correlational) models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, tuned via GridSearchCV"),
      bullet("04_uplift_modeling.py -> causal (incremental) models: T-Learner, X-Learner, econml Causal Forest"),
      bullet("05_policy_simulation.py -> targeting policy comparison and ROI simulation"),
      bullet("06_llm_explanations.py -> grounded natural-language decision support"),

      new Paragraph({ children: [new PageBreak()] }),
      h1("4. Data Preprocessing & Exploratory Analysis"),
      p("Cleaning report: 64,000 raw rows -> 0 missing values -> a positional customer_id assigned (the original file has none) -> 6,562 rows that coincidentally share identical values across every other column (reported, not dropped: with no unique identifier, these are very plausibly distinct customers, not duplicate records) -> 3,593 statistical outliers detected in historical spend via the IQR method (capped, not dropped, since high-value customers are informative rather than noise) -> 64,000 clean rows with 15 engineered/raw columns."),
      p("A randomization balance check (t-tests on continuous covariates, chi-square tests on categorical covariates, treatment vs. control) confirmed the treatment assignment is statistically independent of every observed covariate (all p > 0.4) -- the prerequisite for the treatment-effect estimates in Section 5 to be causally valid rather than confounded correlations."),
      img(`${FIG}/01_eda_overview.png`, 6100),

      h1("5. Modeling"),
      h2("5.1 Baseline Predictive Models (the correlational question)"),
      p("Four models were trained to predict visit probability, tuned via 3-fold cross-validated GridSearchCV on ROC-AUC:"),
      table(
        ["Model", "Test AUC", "Test Accuracy", "Precision/Recall @0.5"],
        [
          ["Logistic Regression (best)", "0.633", "0.853", "0.0 / 0.0"],
          ["Gradient Boosting", "0.630", "0.853", "0.0 / 0.0"],
          ["Random Forest", "0.628", "0.853", "0.0 / 0.0"],
          ["Decision Tree", "0.619", "0.853", "0.0 / 0.0"],
        ],
        [3200, 2100, 2100, 2100]
      ),
      new Paragraph({ text: "", spacing: { after: 160 } }),
      p("Precision/recall are 0 at the default 0.5 decision threshold because the positive class (visit) is only ~14.7% of the population -- an honest, expected result for an imbalanced base rate, not a bug. It is also the exact reason correlational classifiers are the wrong tool for campaign targeting: they rank who is likely to visit at all, not who visits because of the campaign. That gap motivates Section 5.2.", { italics: true }),
      img(`${FIG}/02_baseline_roc_curves.png`, 4600),
      img(`${FIG}/03_feature_importance.png`, 4600),

      h2("5.2 Causal Uplift Models (the causal question)"),
      p("Three heterogeneous treatment effect estimators were implemented. Because this is real data, no customer's true counterfactual outcome is ever observable (we only see what happened, not what would have happened under the other treatment) -- so there is no ground-truth ITE to compare against, unlike a synthetic setup. Models are instead evaluated by AUUC (Area Under the Uplift Curve) on a held-out test set: cumulative incremental visits gained when targeting the top-K% of customers by predicted uplift, compared to random targeting. This is the standard, defensible evaluation approach for real-world uplift modeling:"),
      table(
        ["Model", "AUUC (held-out test set)", "Mean predicted uplift"],
        [
          ["T-Learner (best)", "417.9", "+6.38pp"],
          ["X-Learner", "414.3", "+6.36pp"],
          ["Causal Forest (econml)", "408.6", "+6.44pp"],
          ["Random targeting (baseline)", "338.7", "--"],
        ],
        [3900, 3100, 2700]
      ),
      new Paragraph({ text: "", spacing: { after: 160 } }),
      p("All three causal models clearly beat random targeting, confirming real, learnable heterogeneity in how customers respond to email. The T-Learner had the highest AUUC on this dataset -- notably not the Causal Forest, which is what a synthetic/idealized setup would predict. This is a genuine, honest finding rather than a foregone conclusion: on real, noisy binary outcomes with a modest treatment effect, a simpler two-model estimator can outperform a more sophisticated one, though its individual-customer predictions can also swing to more extreme values (see Section 7) -- a real limitation worth flagging to a business stakeholder, not smoothing over. T-Learner was used as the primary scoring model for Sections 6 and 7.", { italics: true }),
      img(`${FIG}/04_qini_curve.png`, 4600),
      img(`${FIG}/05_ite_distribution.png`, 6100),

      new Paragraph({ children: [new PageBreak()] }),
      h1("6. Policy Simulation & ROI Analysis"),
      p("Four targeting policies were simulated on the held-out test set (19,200 customers), using an empirically-derived revenue-per-incremental-visit of $7.41 (= average order value among converters x conversion-rate-given-visit) and an assumed cost of $0.10 per email sent:"),
      table(
        ["Policy", "Customers targeted", "Cost", "Incremental visits", "Profit", "ROI"],
        [
          ["A) Target ALL customers", "19,200", "$1,920", "1,225.8", "$7,160.14", "372.9%"],
          ["B) Target NO ONE", "0", "$0", "0.0", "$0", "--"],
          ["C) Target positive-uplift only", "19,019", "$1,902", "1,241.9", "$7,297.66", "383.7%"],
          ["D) Target optimal top-97% by uplift", "18,624", "$1,862", "1,238.2", "$7,309.32", "392.5%"],
        ],
        [3200, 1800, 1300, 1700, 1500, 1000]
      ),
      new Paragraph({ text: "", spacing: { after: 160 } }),
      p("Policy D (the ROI-maximizing cutoff, found by sweeping the targeting fraction from 1% to 100%) delivers the highest simulated profit and ROI. Unlike an idealized synthetic scenario, the improvement over blanket targeting here is modest (+19.6pp ROI, ~3% fewer emails) -- because on this real dataset, 18,944 of 19,200 customers (98.7%) show genuinely positive predicted uplift. That is itself the honest finding: for this campaign, the decision that matters most isn't broad email-vs-no-email targeting, it's precisely identifying the small minority (162 customers, 0.8%) where contact is predicted to backfire, which Section 7 addresses directly.", { bold: true }),
      img(`${FIG}/06_policy_roi_comparison.png`, 6100),

      h1("7. Explainable AI / LLM Decision-Support Layer"),
      p("Per the grounding guardrail in Section 3, the language layer only narrates a pre-computed 'evidence object' (predicted uplift, model-agreement confidence band, rule-based top drivers, recommended action) -- it cannot introduce a number that wasn't already verified upstream. Example output for a real sleeping-dog customer, where all three models agree on direction but the confidence band is deliberately set to Low given the size of the effect:"),
      new Paragraph({
        indent: { left: 400 },
        spacing: { after: 160 },
        children: [new TextRun({
          text: "\"Sending this customer a promotional email is predicted to decrease their visit probability by 67.45 percentage points. Confidence: Low (T-Learner -67.45pp, X-Learner -80.68pp, Causal Forest -67.45pp). Primary factors: newer customer; recent purchase activity; high historical spend. Recommended action: DO NOT TARGET.\"",
          italics: true, size: 20,
        })],
      }),
      p("The Low confidence flag on a large-magnitude estimate like this is deliberate: it signals to a human reviewer that an effect this size on real, noisy binary data warrants judgment before acting, rather than presenting a single number as unquestionable truth."),
      p("Portfolio-level summary across all 19,200 scored customers: the system recommends actively targeting 18,944 customers, avoiding 162 who show a predicted NEGATIVE response to email (a 'sleeping dog' effect where contact would reduce their visit probability), and treats the remaining 94 as low priority. Correctly identifying sleeping-dog customers -- something a standard classifier cannot do at all -- is one of uplift modeling's clearest practical advantages, even when (as here) they're a small share of the base."),

      h1("8. Verification Summary"),
      p("Every stage above was executed in this environment (not simulated) and produced the logged, reproducible artifacts referenced in this report:"),
      bullet("Real dataset fetched from a public GitHub mirror and verified against Hillstrom's published statistics before use (row count, conversion rate, mean spend all matched)"),
      bullet("Data cleaning report + randomization balance check -> statistically confirmed valid experiment (all covariates p > 0.4)"),
      bullet("4 baseline models, 3-fold CV hyperparameter search -> best AUC 0.633 (Logistic Regression)"),
      bullet("3 uplift models evaluated by AUUC on held-out data -> T-Learner best (AUUC 417.9 vs 338.7 random)"),
      bullet("Policy sweep across 100 targeting thresholds -> optimal ROI +19.6pp over blanket targeting"),
      bullet("10 sample + 1 portfolio-level grounded LLM explanations generated and spot-checked"),
      bullet("Full pipeline run end-to-end via orchestrator -> outputs/pipeline_run_log.json shows SUCCESS on all 6 stages"),
      bullet("Approval gate exercised -> campaign_recommendation_STAGING.json produced, then approve_and_release() -> campaign_recommendation_RELEASED.json"),

      h1("9. Limitations & Next Steps"),
      bullet("T-Learner's individual-customer predictions can swing to large magnitudes (see the -67pp example in Section 7); this is a known weakness of two-model uplift estimators on noisy real data, which is exactly why the system reports a separate model-agreement confidence band rather than presenting any single number as certain."),
      bullet("The LLM explanation layer ships with a deterministic template narrator by default (no external dependency); a real Claude API call is implemented and can be enabled via one flag once a key is configured."),
      bullet("ROI assumptions ($0.10/email, empirically-derived revenue-per-visit) are editable constants at the top of 05_policy_simulation.py and should be replaced with the organization's real unit economics."),
      bullet("Mens vs. Womens campaign was collapsed into a single 'any email' treatment for the main analysis; a natural extension is a 3-arm uplift model to separately optimize creative selection per customer."),

      new Paragraph({ children: [new PageBreak()] }),
      h1("10. Generalization: Any Dataset, Plus Memory"),
      p("Two capabilities were added after the initial build: the pipeline now runs on any campaign dataset, not just Hillstrom, and it remembers every run instead of overwriting the last one."),
      h2("10.1 Any-CSV support"),
      p("A schema-inference layer (schema_config.py) auto-detects the treatment, outcome, revenue, and ID columns of any uploaded CSV from column-name patterns, normalizes whatever treatment format it finds (Yes/No, True/False, multi-category segments, etc.) into a clean 0/1 signal, and -- critically -- excludes any column that looks like a second treatment or outcome variable from the feature set, preventing the kind of leakage that would otherwise silently bias every causal estimate."),
      p("This was validated on a second real dataset with a completely different schema: the Starbucks promotion-strategy dataset (84,534 rows; columns Promotion Yes/No, purchase, and seven anonymized features V1-V7; no revenue column at all). The pipeline ran end-to-end with zero code changes and surfaced a genuinely different, plausible finding -- blanket targeting is actually unprofitable on that dataset (-51.8% ROI), and only careful uplift-based targeting of the top 11% of customers turns it profitable (+19.8% ROI). That the two datasets produced different, sensible business conclusions is the evidence that the generalization is real rather than coincidental.", { italics: true }),
      h2("10.2 Memory (run history)"),
      p("The orchestrator now assigns every completed run a timestamped ID, copies its full outputs and figures to runs/<run_id>/ (never overwriting a prior run), and appends a summary -- dataset name, best baseline and uplift models, AUUC, and ROI lift -- to runs/registry.json. A new Run History page in the Streamlit app reads this registry directly: it lists every dataset the system has ever been run on, charts ROI lift across all of them side by side, and lets you browse any past run's figures without re-running anything."),

      h1("11. Alternative Project Name Suggestions"),
      p("The current name, \"ImpactAI,\" is solid but generic and lightly collides with several existing products/companies of the same name. A few alternatives that keep the causal-inference positioning front and center:"),
      table(
        ["Name", "Why it works"],
        [
          ["CausalLift", "Directly names the two core techniques (causal inference + uplift modeling); short, memorable, easy to say in an interview"],
          ["UpliftIQ", "Signals intelligence/decision-support layer on top of uplift modeling; sounds product-ready"],
          ["TrueImpact", "Plays on \"who purchased BECAUSE of us\" -- the project's central thesis -- while staying close to the original name"],
          ["Incremental", "Single-word, confident, literally the statistic being estimated (incremental treatment effect); works well as a company/product name"],
          ["CausalEdge", "Positions the causal-inference skill as a competitive edge, which matches the interview-payoff framing in the brief"],
          ["WhyBuy", "Playful, memorable, directly encodes the \"why\" (causal) vs. \"who\" (predictive) distinction"],
        ],
        [2200, 7300]
      ),
      new Paragraph({ text: "", spacing: { after: 160 } }),
      p("Recommendation: CausalLift or UpliftIQ if the goal is to signal technical depth (interview/portfolio use); TrueImpact if the goal is to keep it business-audience friendly for a capstone presentation.", { bold: true }),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("/home/claude/impactai/outputs/ImpactAI_Capstone_Report.docx", buf);
  console.log("Report written.");
});
