"""
ImpactAI - Data Preprocessing & Exploratory Data Analysis Module (GENERIC)

Performs: missing value handling, duplicate handling, dtype correction,
outlier detection (IQR method), feature engineering, EDA plots, and a
randomization balance check -- driven entirely by run_config.json (written
by schema_config.py), so it works on any campaign dataset, not just Hillstrom.
"""

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
import sys
sys.path.insert(0, str(SRC_DIR))
from schema_config import load_config

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = str(ROOT / "data" / "dataset.csv")
FIG_DIR = str(ROOT / "figures")

CFG = load_config()
ID_COL = CFG.get("id_col")
TREATMENT_COL = CFG["treatment_col"]
OUTCOME_COL = CFG["outcome_col"]
NUM_FEATURES = CFG["numeric_features"]
CAT_FEATURES = CFG["categorical_features"]
REVENUE_COL = CFG.get("revenue_col")


def load_and_clean():
    df = pd.read_csv(DATA_PATH)
    report = {}

    report["raw_shape"] = df.shape
    report["missing_values"] = int(df.isnull().sum().sum())

    #  Missing value handling 
    df = df.dropna()

    #  Duplicate handling 
    # If a real ID column exists, only drop exact ID duplicates and separately
    # report (without removing) rows that coincidentally match on every other
    # column -- with no unique identifier, those could be genuinely distinct
    # records, not corrupted duplicates. If no ID column exists at all, fall
    # back to standard exact-row deduplication.
    if ID_COL and ID_COL in df.columns:
        df = df.drop_duplicates(subset=[ID_COL])
        report["rows_sharing_all_other_columns"] = int(
            df.drop(columns=[ID_COL]).duplicated().sum()
        )
    else:
        before = len(df)
        df = df.drop_duplicates()
        report["exact_duplicate_rows_dropped"] = before - len(df)

    #   Dtype correction 
    for c in CAT_FEATURES + ([TREATMENT_COL] if df[TREATMENT_COL].dtype == object else []):
        if c in df.columns:
            df[c] = df[c].astype("category")
    for c in NUM_FEATURES + [TREATMENT_COL, OUTCOME_COL]:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if REVENUE_COL and REVENUE_COL in df.columns:
        df[REVENUE_COL] = df[REVENUE_COL].astype(float)
    df = df.dropna(subset=[TREATMENT_COL, OUTCOME_COL])

    #   Outlier detection (IQR method) on the highest-variance numeric feature 
    def iqr_bounds(s):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        return q1 - 1.5 * iqr, q3 + 1.5 * iqr

    outlier_target = None
    if NUM_FEATURES:
        # pick the numeric feature with the largest coefficient of variation
        # as the one most likely to have meaningful outliers worth reporting
        cvs = {c: df[c].std() / (abs(df[c].mean()) + 1e-9) for c in NUM_FEATURES if df[c].std() > 0}
        if cvs:
            outlier_target = max(cvs, key=cvs.get)
            lo, hi = iqr_bounds(df[outlier_target])
            n_outliers = int(((df[outlier_target] < lo) | (df[outlier_target] > hi)).sum())
            # Cap rather than drop -- extreme-but-real values are informative,
            # not noise, and dropping them would bias the causal estimate
            df[f"{outlier_target}_capped"] = df[outlier_target].clip(lo, hi)
            report["outlier_column_checked"] = outlier_target
            report["outliers_iqr"] = n_outliers

    report["clean_shape"] = df.shape

    #   Feature engineering 
    if outlier_target:
        df[f"log_{outlier_target}"] = np.log1p(df[outlier_target].clip(lower=0))

    return df, report


def run_eda(df):
    n_panels = 4 + (1 if CAT_FEATURES else 0) + (1 if len(NUM_FEATURES) >= 2 else 0)
    ncols = 3
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.array(axes).reshape(-1)
    panel = 0

    # 1. Treatment group sizes
    df[TREATMENT_COL].value_counts().sort_index().plot(kind="bar", ax=axes[panel], color=["#DD8452", "#4C72B0"])
    axes[panel].set_title(f"Group Sizes by '{TREATMENT_COL}' (0=Control, 1=Treated)")
    axes[panel].set_ylabel("Customers")
    axes[panel].tick_params(axis='x', rotation=0)
    panel += 1

    # 2. Outcome rate by treatment
    df.groupby(TREATMENT_COL)[OUTCOME_COL].mean().plot(kind="bar", ax=axes[panel], color=["#DD8452", "#4C72B0"])
    axes[panel].set_title(f"'{OUTCOME_COL}' Rate by Treatment Group")
    axes[panel].set_ylabel(f"{OUTCOME_COL} rate")
    axes[panel].tick_params(axis='x', rotation=0)
    panel += 1

    # 3. Primary numeric feature distribution
    if NUM_FEATURES:
        axes[panel].hist(df[NUM_FEATURES[0]], bins=50, color="#4C72B0")
        axes[panel].set_title(f"Distribution of '{NUM_FEATURES[0]}'")
        axes[panel].set_xlabel(NUM_FEATURES[0])
        panel += 1

    # 4. Outcome rate by first categorical feature x treatment (if available)
    if CAT_FEATURES:
        cat = CAT_FEATURES[0]
        pivot = df.groupby([cat, TREATMENT_COL], observed=True)[OUTCOME_COL].mean().unstack()
        pivot.plot(kind="bar", ax=axes[panel])
        axes[panel].set_title(f"'{OUTCOME_COL}' Rate by '{cat}' x Treatment")
        axes[panel].tick_params(axis='x', rotation=20)
        panel += 1

    # 5. Second numeric feature vs. treatment, if available
    if len(NUM_FEATURES) >= 2:
        second = NUM_FEATURES[1]
        bins = pd.qcut(df[second], q=min(4, df[second].nunique()), duplicates="drop")
        pivot2 = df.groupby([bins, TREATMENT_COL], observed=True)[OUTCOME_COL].mean().unstack()
        pivot2.plot(kind="bar", ax=axes[panel])
        axes[panel].set_title(f"'{OUTCOME_COL}' Rate by '{second}' Quartile x Treatment")
        axes[panel].tick_params(axis='x', rotation=20)
        panel += 1

    # Correlation heatmap of numeric features + treatment + outcome
    corr_cols = [c for c in NUM_FEATURES if c in df.columns] + [TREATMENT_COL, OUTCOME_COL]
    if REVENUE_COL and REVENUE_COL in df.columns:
        corr_cols.append(REVENUE_COL)
    corr_cols = list(dict.fromkeys(corr_cols))  # dedupe, preserve order
    num_df = df[corr_cols].apply(pd.to_numeric, errors="coerce")
    corr = num_df.corr()
    im = axes[panel].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[panel].set_xticks(range(len(corr.columns)))
    axes[panel].set_xticklabels(corr.columns, rotation=90)
    axes[panel].set_yticks(range(len(corr.columns)))
    axes[panel].set_yticklabels(corr.columns)
    axes[panel].set_title("Correlation Matrix")
    plt.colorbar(im, ax=axes[panel], fraction=0.046)
    panel += 1

    for extra in range(panel, len(axes)):
        axes[extra].axis("off")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/01_eda_overview.png", dpi=130)
    plt.close()
    print(f"Saved -> {FIG_DIR}/01_eda_overview.png")


def randomization_check(df):
    """Verify treatment assignment is independent of covariates (sanity check
    that this is a valid randomized experiment, prerequisite for causal ID).
    Runs automatically over whatever numeric/categorical features the schema
    inference found -- no hardcoded column names."""
    from scipy import stats
    results = {}
    for col in NUM_FEATURES:
        t = df.loc[df[TREATMENT_COL] == 1, col]
        c = df.loc[df[TREATMENT_COL] == 0, col]
        if len(t) > 1 and len(c) > 1:
            stat, p = stats.ttest_ind(t, c, nan_policy="omit")
            results[col] = {"t_stat": round(float(stat), 3), "p_value": round(float(p), 3)}
    for col in CAT_FEATURES:
        ct = pd.crosstab(df[col], df[TREATMENT_COL])
        if ct.shape[0] > 1 and ct.shape[1] > 1:
            chi2, p, _, _ = stats.chi2_contingency(ct)
            results[col] = {"chi2": round(float(chi2), 3), "p_value": round(float(p), 3)}
    return results


if __name__ == "__main__":
    df, report = load_and_clean()
    print("=== Data Cleaning Report ===")
    for k, v in report.items():
        print(f"{k}: {v}")

    df.to_csv(str(ROOT / "data" / "dataset_clean.csv"), index=False)
    print("\nSaved cleaned data -> data/dataset_clean.csv")

    run_eda(df)

    print("\nRandomization Balance Check (treatment should be independent of covariates) ")
    checks = randomization_check(df)
    for k, v in checks.items():
        print(f"{k}: {v}")
    n_imbalanced = sum(1 for v in checks.values() if v["p_value"] < 0.05)
    if n_imbalanced > 0:
        print(f"\nWARNING: {n_imbalanced} covariate(s) show statistically significant "
              f"imbalance (p < 0.05) between treatment and control. This may indicate "
              f"the treatment was not truly randomized -- causal estimates downstream "
              f"should be interpreted with more caution.")
    else:
        print("\nAll covariates balanced (p > 0.05) -- consistent with valid randomization.")
