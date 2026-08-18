"""
ImpactAI - Policy Simulation & ROI Analysis Module

Compares business policies:
  A) Target ALL customers (blanket campaign -- status quo)
  B) Target NO ONE (baseline, no cost)
  C) Target only top-K% by predicted uplift (uplift-optimized policy),
     swept across K to find the ROI-maximizing cutoff.

Cost/revenue assumptions (clearly stated, editable):
  - cost_per_email: cost to send one promotional email
  - revenue_per_incremental_visit: expected downstream $ value of one
    additional visit (converted from conversion rate * avg order value,
    using the observed spend data)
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

OUT_DIR = str(ROOT / "outputs")
FIG_DIR = str(ROOT / "figures")

CFG = load_config()
OUTCOME = CFG["outcome_col"]
REVENUE_COL = CFG.get("revenue_col")
DEFAULT_REVENUE_PER_OUTCOME = 5.00  # fallback $ value if no revenue column exists in the dataset

# --- Business assumptions (documented, adjustable) ---
COST_PER_EMAIL = CFG.get("cost_per_treatment", 0.10)  # $ cost to send one email/contact


def estimate_revenue_per_incremental_outcome(df):
    """Works on any dataset: if a revenue-like column was detected (e.g.
    'spend'), use the average revenue among positive-outcome rows as the $
    value of one incremental outcome. If no revenue column exists at all,
    fall back to a documented flat default rather than crashing or
    guessing silently."""
    if REVENUE_COL and REVENUE_COL in df.columns:
        positive = df[df[OUTCOME] == 1]
        if len(positive) > 0 and positive[REVENUE_COL].mean() > 0:
            value = positive[REVENUE_COL].mean()
            print(f"Revenue column '{REVENUE_COL}' found. "
                  f"Mean {REVENUE_COL} among positive-{OUTCOME} rows: ${value:.3f}")
            return value
    print(f"No usable revenue column found -- falling back to a default "
          f"${DEFAULT_REVENUE_PER_OUTCOME:.2f} per incremental '{OUTCOME}'. "
          f"Edit DEFAULT_REVENUE_PER_OUTCOME in this file with real unit economics.")
    return DEFAULT_REVENUE_PER_OUTCOME


def simulate():
    df = pd.read_csv(f"{OUT_DIR}/scored_customers.csv")

    revenue_per_incremental_visit = estimate_revenue_per_incremental_outcome(df)
    print(f"=> Assumed revenue per incremental '{OUTCOME}': ${revenue_per_incremental_visit:.3f}")

    n = len(df)
    with open(f"{OUT_DIR}/best_uplift_model.txt") as f:
        best_model_name = f.read().strip()
    model_col = {
        "T-Learner": "ite_t_learner",
        "X-Learner": "ite_x_learner",
        "Causal Forest": "ite_causal_forest",
    }[best_model_name]
    print(f"Using best uplift model from stage 04: {best_model_name} ({model_col})")
    ite = df[model_col].values

    # --- Policy A: Target ALL ---
    cost_all = n * COST_PER_EMAIL
    # incremental visits gained = sum of ITE across ALL customers (whether it helps or hurts)
    incr_visits_all = ite.sum()
    revenue_all = incr_visits_all * revenue_per_incremental_visit
    roi_all = (revenue_all - cost_all) / cost_all

    # --- Policy B: Target NONE ---
    cost_none, revenue_none, roi_none = 0.0, 0.0, np.nan

    # --- Policy C: Target top-K% by predicted uplift, swept over K ---
    order = np.argsort(-ite)
    ite_sorted = ite[order]
    fractions = np.linspace(0.01, 1.0, 100)
    sweep = []
    for frac in fractions:
        k = max(1, int(n * frac))
        targeted_ite = ite_sorted[:k]
        cost_k = k * COST_PER_EMAIL
        incr_visits_k = targeted_ite.sum()
        revenue_k = incr_visits_k * revenue_per_incremental_visit
        profit_k = revenue_k - cost_k
        roi_k = profit_k / cost_k if cost_k > 0 else np.nan
        sweep.append({
            "pct_targeted": round(frac * 100, 1),
            "n_targeted": k,
            "cost": round(cost_k, 2),
            "incremental_visits": round(incr_visits_k, 2),
            "revenue": round(revenue_k, 2),
            "profit": round(profit_k, 2),
            "roi_pct": round(roi_k * 100, 1) if not np.isnan(roi_k) else np.nan,
        })
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(f"{OUT_DIR}/policy_sweep.csv", index=False)

    best_row = sweep_df.loc[sweep_df["profit"].idxmax()]
    print(f"\nOptimal policy: target top {best_row['pct_targeted']}% "
          f"({int(best_row['n_targeted'])} customers) "
          f"-> profit ${best_row['profit']:.2f}, ROI {best_row['roi_pct']:.1f}%")

    # Natural policy: only target customers with POSITIVE predicted uplift
    positive_mask = ite > 0
    n_positive = positive_mask.sum()
    cost_pos = n_positive * COST_PER_EMAIL
    incr_visits_pos = ite[positive_mask].sum()
    revenue_pos = incr_visits_pos * revenue_per_incremental_visit
    profit_pos = revenue_pos - cost_pos
    roi_pos = profit_pos / cost_pos if cost_pos > 0 else np.nan

    summary = pd.DataFrame([
        {"policy": "A) Target ALL customers", "n_targeted": n, "cost": round(cost_all, 2),
         "incremental_visits": round(incr_visits_all, 2), "revenue": round(revenue_all, 2),
         "profit": round(revenue_all - cost_all, 2), "roi_pct": round(roi_all * 100, 1)},
        {"policy": "B) Target NO ONE", "n_targeted": 0, "cost": 0.0,
         "incremental_visits": 0.0, "revenue": 0.0, "profit": 0.0, "roi_pct": np.nan},
        {"policy": "C) Target only POSITIVE-uplift customers", "n_targeted": int(n_positive),
         "cost": round(cost_pos, 2), "incremental_visits": round(incr_visits_pos, 2),
         "revenue": round(revenue_pos, 2), "profit": round(profit_pos, 2), "roi_pct": round(roi_pos * 100, 1)},
        {"policy": f"D) Target optimal top-{best_row['pct_targeted']}% by predicted uplift",
         "n_targeted": int(best_row["n_targeted"]), "cost": best_row["cost"],
         "incremental_visits": best_row["incremental_visits"], "revenue": best_row["revenue"],
         "profit": best_row["profit"], "roi_pct": best_row["roi_pct"]},
    ])
    summary.to_csv(f"{OUT_DIR}/policy_comparison_summary.csv", index=False)
    print("\n=== Policy Comparison Summary ===")
    print(summary.to_string(index=False))

    # --- Plot: profit curve across targeting fraction ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].plot(sweep_df["pct_targeted"], sweep_df["profit"], color="#4C72B0")
    axes[0].axvline(best_row["pct_targeted"], color="red", linestyle="--",
                     label=f"Optimal cutoff ({best_row['pct_targeted']}%)")
    axes[0].set_xlabel("% of customers targeted (ranked by predicted uplift)")
    axes[0].set_ylabel("Simulated Profit ($)")
    axes[0].set_title("Profit vs. Targeting Fraction")
    axes[0].legend()
    axes[0].axhline(0, color="k", linewidth=0.7)

    policies_plot = summary[summary["policy"] != "B) Target NO ONE"]
    axes[1].bar(policies_plot["policy"], policies_plot["roi_pct"], color=["#DD8452", "#55A868", "#4C72B0"])
    axes[1].set_ylabel("ROI (%)")
    axes[1].set_title("ROI by Targeting Policy")
    axes[1].tick_params(axis="x", rotation=15)
    for i, v in enumerate(policies_plot["roi_pct"]):
        axes[1].text(i, v, f"{v:.0f}%", ha="center", va="bottom" if v >= 0 else "top")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/06_policy_roi_comparison.png", dpi=130)
    plt.close()

    print(f"\nSaved -> {OUT_DIR}/policy_sweep.csv, policy_comparison_summary.csv")
    print(f"Saved -> {FIG_DIR}/06_policy_roi_comparison.png")

    return summary, sweep_df


if __name__ == "__main__":
    simulate()
