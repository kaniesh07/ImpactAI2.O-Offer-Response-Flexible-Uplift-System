"""
ImpactAI - Custom Dataset Loader

Entry point for running the pipeline on ANY user-supplied campaign CSV,
instead of the built-in Hillstrom dataset. Copies the file to the canonical
path (data/dataset.csv), infers (or applies overridden) column roles via
schema_config.py, and writes run_config.json for every downstream stage.

USAGE:
  python3 01_load_custom_data.py <path_to_csv> [overrides.json]

  overrides.json (optional) can specify any of:
    {
      "treatment_col": "...", "outcome_col": "...", "revenue_col": "...",
      "id_col": "...", "cost_per_treatment": 0.10
    }
  Any field not given is auto-inferred.

MINIMUM REQUIREMENTS ON THE INPUT CSV:
  - At least one column that can serve as a binary (or auto-binarizable)
    treatment indicator.
  - At least one binary outcome column.
  - At least one row per treatment/outcome combination (enough data to
    fit a model -- a few hundred rows minimum is recommended for anything
    beyond a smoke test).
If schema inference can't confidently find a treatment or outcome column,
this script exits with a clear error rather than guessing and silently
producing meaningless results.
"""

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
import sys
import json
import shutil
import pandas as pd

sys.path.insert(0, str(SRC_DIR))
from schema_config import infer_schema, save_config

DEST = str(ROOT / "data" / "dataset.csv")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 01_load_custom_data.py <path_to_csv> [overrides.json]")
        sys.exit(1)

    input_path = sys.argv[1]
    overrides = {}
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as f:
            overrides = json.load(f)

    print(f"Loading custom dataset from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    # Binarize treatment column if the inferred/overridden one is
    # multi-category (e.g. a 3-arm campaign like Hillstrom's segment column)
    cfg_preview = infer_schema(df, overrides)
    if cfg_preview["treatment_col"] is None and cfg_preview["treatment_binarize_source"]:
        from schema_config import binarize_treatment
        df, new_treatment_col = binarize_treatment(df, cfg_preview["treatment_binarize_source"])
        overrides["treatment_col"] = new_treatment_col
        print(f"Derived binary treatment column '{new_treatment_col}' from "
              f"'{cfg_preview['treatment_binarize_source']}'")
    elif cfg_preview["treatment_col"]:
        from schema_config import ensure_binary_numeric_treatment
        normalized_col = ensure_binary_numeric_treatment(df, cfg_preview["treatment_col"])
        overrides["treatment_col"] = normalized_col

    cfg = infer_schema(df, overrides)

    if not cfg["treatment_col"]:
        print("\nERROR: could not determine a treatment column, even after binarization. "
              "Pass one explicitly via overrides.json: {\"treatment_col\": \"your_column\"}")
        sys.exit(1)
    if not cfg["outcome_col"]:
        print("\nERROR: could not determine an outcome column. "
              "Pass one explicitly via overrides.json: {\"outcome_col\": \"your_column\"}")
        sys.exit(1)
    if not cfg["numeric_features"] and not cfg["categorical_features"]:
        print("\nERROR: no usable feature columns remain after excluding "
              "id/treatment/outcome/revenue columns -- nothing to model on.")
        sys.exit(1)

    df.to_csv(DEST, index=False)
    save_config(cfg)

    dataset_label = overrides.get("dataset_name") or f"Custom upload: {input_path.split('/')[-1]}"
    with open(str(ROOT / "data" / "dataset_name.txt"), "w") as f:
        f.write(dataset_label)

    print(f"\nSaved -> {DEST}")
    print(f"Dataset registered as: {dataset_label}")


if __name__ == "__main__":
    main()
