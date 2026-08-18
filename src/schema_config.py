"""
Makes the pipeline work on ANY campaign dataset, not just Hillstrom, by
auto-detecting column roles (treatment, outcome, revenue, features) and
writing them to a single run_config.json that every downstream stage reads
instead of hardcoding column names.

DETECTION HEURISTICS (all overridable via explicit arguments):
  - treatment: a binary (2-value) column whose name matches common patterns
    (treatment/segment/group/arm/variant/test/campaign/email). If a
    multi-category column like "segment" is found instead (e.g. Hillstrom's
    Mens/Womens/No-E-mail), it is auto-binarized (control-like label -> 0,
    everything else -> 1) using keyword matching for "no/none/control".
  - outcome: a binary column whose name matches response-style patterns
    (visit/convert/purchase/click/respond/target/label/outcome/churn/y).
  - revenue: a numeric column whose name matches spend/revenue/amount/value/sales,
    used later for ROI simulation (optional -- policy sim falls back to a
    per-conversion default if none is found).
  - id: a column that looks like a unique identifier (name contains "id",
    or is fully unique) -- excluded from features, used as a stable key.
  - everything else numeric -> numeric feature; everything else
    categorical/object -> categorical feature.

This is intentionally a heuristic, not magic: it always prints its guesses
and writes them to run_config.json where a human (or the Streamlit UI) can
override any single field before the pipeline is actually run.
"""

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
import json
import re
import pandas as pd

CONFIG_PATH = str(ROOT / "data" / "run_config.json")

TREATMENT_PATTERNS = re.compile(r"treat|segment|group|arm|variant|test.?group|campaign|email|assign|promo", re.I)
OUTCOME_PATTERNS = re.compile(r"visit|conver|purchase|click|respond|response|target|label|outcome|churn|^y$|bought|sale", re.I)
REVENUE_PATTERNS = re.compile(r"spend|revenue|amount|value|sales|price|order.?value", re.I)
ID_PATTERNS = re.compile(r"^id$|_id$|^id_|customer.?id|user.?id|record.?id", re.I)
CONTROL_LABEL_PATTERNS = re.compile(r"no|none|control|holdout|baseline", re.I)


def _looks_binary(series):
    return series.nunique(dropna=True) == 2


def infer_treatment_column(df, exclude):
    candidates = [c for c in df.columns if c not in exclude and TREATMENT_PATTERNS.search(c)]
    # Prefer an already-binary column
    for c in candidates:
        if _looks_binary(df[c]):
            return c, None  # (column, derived_binary_source)
    # Otherwise take a multi-category treatment-like column and binarize it
    for c in candidates:
        if df[c].nunique(dropna=True) <= 6:
            return None, c  # signal: needs binarization from this source column
    return None, None


def binarize_treatment(df, source_col, new_col="treatment"):
    """Turn a multi-category campaign/segment column into a binary treatment
    indicator: any category matching a 'control/none/no-email' style keyword
    becomes 0, everything else becomes 1."""
    values = df[source_col].astype(str)
    control_mask = values.str.contains(CONTROL_LABEL_PATTERNS)
    if control_mask.sum() == 0:
        # No obvious control label -- fall back to the most frequent category as control
        control_label = values.value_counts().idxmax()
        control_mask = values == control_label
    df[new_col] = (~control_mask).astype(int)
    return df, new_col


def ensure_binary_numeric_treatment(df, treatment_col):
    """Whatever the treatment column's raw dtype/values look like (Yes/No,
    True/False, 'treatment'/'control', already-0/1, etc.), normalize it to a
    strict {0, 1} integer column so every downstream stage (which compares
    T == 1 / T == 0) works regardless of the source dataset's conventions.
    Returns the (possibly new) column name to use."""
    col = df[treatment_col]
    unique_vals = set(pd.unique(col.dropna()))
    if unique_vals <= {0, 1}:
        df[treatment_col] = col.astype(int)
        return treatment_col
    # Non-numeric or non-{0,1} binary column (e.g. Yes/No, True/False) --
    # reuse the same control-keyword binarization logic, writing into a new
    # column so the original is preserved for reference/EDA.
    new_col = f"{treatment_col}_binary" if treatment_col != "treatment" else "treatment_binary"
    df, new_col = binarize_treatment(df, treatment_col, new_col)
    print(f"  Treatment column '{treatment_col}' had non-numeric values {sorted(map(str, unique_vals))} "
          f"-- normalized to binary column '{new_col}' (0=control-like, 1=treated)")
    return new_col


def infer_outcome_column(df, exclude):
    candidates = [c for c in df.columns if c not in exclude and OUTCOME_PATTERNS.search(c)]
    binary_candidates = [c for c in candidates if _looks_binary(df[c])]
    if binary_candidates:
        return binary_candidates[0]
    if candidates:
        return candidates[0]
    # last resort: any other binary column not already used
    other_binary = [c for c in df.columns if c not in exclude and _looks_binary(df[c])]
    return other_binary[0] if other_binary else None


def infer_revenue_column(df, exclude):
    candidates = [c for c in df.columns if c not in exclude and REVENUE_PATTERNS.search(c)
                  and pd.api.types.is_numeric_dtype(df[c])]
    return candidates[0] if candidates else None


def infer_id_column(df):
    for c in df.columns:
        if ID_PATTERNS.search(c):
            return c
    return None


def infer_schema(df, overrides=None):
    """Main entry point. Returns a config dict AND prints a human-readable
    summary of every inferred choice, since auto-detection should always be
    inspectable, never a silent black box."""
    overrides = overrides or {}
    exclude = set()

    id_col = overrides.get("id_col") or infer_id_column(df)
    if id_col:
        exclude.add(id_col)

    treatment_col = overrides.get("treatment_col")
    binarize_source = None
    if not treatment_col:
        treatment_col, binarize_source = infer_treatment_column(df, exclude)
    if treatment_col:
        exclude.add(treatment_col)
    if binarize_source:
        exclude.add(binarize_source)

    outcome_col = overrides.get("outcome_col") or infer_outcome_column(df, exclude | {binarize_source} if binarize_source else exclude)
    if outcome_col:
        exclude.add(outcome_col)

    revenue_col = overrides.get("revenue_col")
    if revenue_col is None:
        revenue_col = infer_revenue_column(df, exclude)
    if revenue_col:
        exclude.add(revenue_col)

    remaining = [c for c in df.columns if c not in exclude]

    # Safety net: exclude ANY column that looks like a treatment or outcome
    # variable from the feature set, even if it wasn't chosen as the primary
    # one. E.g. Hillstrom's "segment" column perfectly determines "treatment"
    # (leakage of assignment into covariates, which biases every HTE
    # estimate), and a dataset with both "visit" and "conversion" should not
    # use one as a predictive feature for the other -- both are outcomes,
    # not pre-treatment covariates.
    leaky = [c for c in remaining if TREATMENT_PATTERNS.search(c) or OUTCOME_PATTERNS.search(c)]
    if leaky:
        print(f"  Excluding likely treatment/outcome-leaking columns from features: {leaky}")
    remaining = [c for c in remaining if c not in leaky]

    numeric_features = [c for c in remaining if pd.api.types.is_numeric_dtype(df[c])]
    categorical_features = [c for c in remaining if c not in numeric_features]

    config = {
        "id_col": id_col,
        "treatment_col": treatment_col,
        "treatment_binarize_source": binarize_source,
        "outcome_col": outcome_col,
        "revenue_col": revenue_col,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "cost_per_treatment": overrides.get("cost_per_treatment", 0.10),
    }

    print("=== Inferred Dataset Schema ===")
    for k, v in config.items():
        print(f"  {k}: {v}")
    if binarize_source:
        print(f"  NOTE: treatment column will be derived from '{binarize_source}' "
              f"(multi-category -> binary, control-like label = 0)")
    if not treatment_col and not binarize_source:
        print("  WARNING: could not confidently infer a treatment column -- pass treatment_col explicitly.")
    if not outcome_col:
        print("  WARNING: could not confidently infer an outcome column -- pass outcome_col explicitly.")

    return config


def save_config(config, path=CONFIG_PATH):
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved run config -> {path}")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "hillstrom.csv")
    df = pd.read_csv(csv_path)
    cfg = infer_schema(df)
    save_config(cfg)
