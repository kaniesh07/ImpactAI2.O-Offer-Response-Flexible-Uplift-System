"""
ImpactAI - Causal Uplift Modeling Module (REAL DATA)

Implements three heterogeneous treatment effect (HTE) estimators:
  1. T-Learner   (two separate outcome models, treated vs control)
  2. X-Learner   (cross-imputes effects, propensity-weighted -- better
                  when treatment groups are imbalanced or effects are sparse)
  3. Causal Forest (econml's CausalForestDML -- genuine non-parametric
                  causal forest, not a proxy)

IMPORTANT DIFFERENCE FROM A SYNTHETIC-DATA SETUP: this is the real Hillstrom
dataset, so there is no known ground-truth individual treatment effect for
any customer -- that information is fundamentally unobservable (we only
ever see one of the two potential outcomes per customer). Models are
therefore evaluated the way uplift models are actually evaluated in
practice: by the AUUC (Area Under the Uplift Curve) / Qini metric on a
held-out test set, which only requires observed outcomes and treatment
assignment, not a known individual effect.
"""

import os
import json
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

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from econml.dml import CausalForestDML

DATA_PATH = str(ROOT / "data" / "dataset_clean.csv")
FIG_DIR = str(ROOT / "figures")
OUT_DIR = str(ROOT / "outputs")

CFG = load_config()
NUM_FEATURES = CFG["numeric_features"]
CAT_FEATURES = CFG["categorical_features"]
OUTCOME = CFG["outcome_col"]
TREATMENT = CFG["treatment_col"]


def featurize(df):
    if CAT_FEATURES:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        cat_arr = ohe.fit_transform(df[CAT_FEATURES])
        cat_cols = list(ohe.get_feature_names_out(CAT_FEATURES))
        X = np.hstack([df[NUM_FEATURES].values, cat_arr]) if NUM_FEATURES else cat_arr
        feat_names = NUM_FEATURES + cat_cols
    else:
        X = df[NUM_FEATURES].values
        feat_names = list(NUM_FEATURES)
    return X, feat_names


def t_learner(X_train, T_train, Y_train, X_apply):
    m1 = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    m0 = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    m1.fit(X_train[T_train == 1], Y_train[T_train == 1])
    m0.fit(X_train[T_train == 0], Y_train[T_train == 0])
    ite = m1.predict(X_apply) - m0.predict(X_apply)
    return ite, (m1, m0)


def x_learner(X_train, T_train, Y_train, X_apply):
    """X-Learner (Kunzel et al. 2019)."""
    m1 = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    m0 = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    m1.fit(X_train[T_train == 1], Y_train[T_train == 1])
    m0.fit(X_train[T_train == 0], Y_train[T_train == 0])

    X1, Y1 = X_train[T_train == 1], Y_train[T_train == 1]
    X0, Y0 = X_train[T_train == 0], Y_train[T_train == 0]

    D1 = Y1 - m0.predict(X1)
    D0 = m1.predict(X0) - Y0

    tau1 = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    tau0 = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)
    tau1.fit(X1, D1)
    tau0.fit(X0, D0)

    g_model = LogisticRegression(max_iter=1000)
    g_model.fit(X_train, T_train)
    g = np.clip(g_model.predict_proba(X_apply)[:, 1], 0.01, 0.99)

    ite = g * tau0.predict(X_apply) + (1 - g) * tau1.predict(X_apply)
    return ite, (tau1, tau0, g_model)


def causal_forest(X_train, T_train, Y_train, X_apply):
    est = CausalForestDML(
        model_y=GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
        model_t=LogisticRegression(max_iter=1000),
        discrete_treatment=True,
        n_estimators=300,
        min_samples_leaf=50,
        max_depth=6,
        random_state=42,
        cv=3,
    )
    est.fit(Y_train, T_train, X=X_train)
    ite = est.effect(X_apply)
    return ite, est


def qini_curve(y_true, treatment, uplift_scores, n_bins=20):
    """Cumulative incremental responders gained, targeting top-K% by
    predicted uplift, vs. random targeting. Standard uplift-model
    evaluation metric that only needs observed outcomes (no ground-truth
    ITE required) -- the correct choice on real data."""
    order = np.argsort(-uplift_scores)
    y, t = y_true[order], treatment[order]
    n = len(y)
    fractions = np.linspace(0.05, 1.0, n_bins)
    qini_vals = []
    for frac in fractions:
        k = int(n * frac)
        y_k, t_k = y[:k], t[:k]
        n1, n0 = t_k.sum(), (1 - t_k).sum()
        if n1 == 0 or n0 == 0:
            qini_vals.append(0.0)
            continue
        uplift = y_k[t_k == 1].sum() / n1 - y_k[t_k == 0].sum() / n0
        qini_vals.append(uplift * n1)
    return fractions, np.array(qini_vals)


def auuc(fractions, qini_vals):
    """Area under the uplift/Qini curve -- higher is better. Single-number
    summary used to rank the three models against each other."""
    return float(np.trapezoid(qini_vals, fractions))


def main():
    df = pd.read_csv(DATA_PATH)

    X, feat_names = featurize(df)
    T = df[TREATMENT].values
    Y = df[OUTCOME].values

    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx, test_size=0.3, random_state=42, stratify=T)

    X_train, X_test = X[idx_train], X[idx_test]
    T_train, T_test = T[idx_train], T[idx_test]
    Y_train, Y_test = Y[idx_train], Y[idx_test]

    print("Fitting T-Learner...")
    ite_t, _ = t_learner(X_train, T_train, Y_train, X_test)

    print("Fitting X-Learner...")
    ite_x, _ = x_learner(X_train, T_train, Y_train, X_test)

    print("Fitting Causal Forest (econml CausalForestDML)...")
    ite_cf, cf_model = causal_forest(X_train, T_train, Y_train, X_test)

    # --- Evaluate via AUUC on held-out test set (no ground truth needed) ---
    results = {}
    rng = np.random.default_rng(0)
    random_scores = rng.permutation(ite_cf)  # random-targeting baseline, same score range

    model_scores = {
        "T-Learner": ite_t,
        "X-Learner": ite_x,
        "Causal Forest": ite_cf,
        "Random targeting (baseline)": random_scores,
    }
    qini_results = {}
    for name, scores in model_scores.items():
        fracs, qvals = qini_curve(Y_test, T_test, scores)
        qini_results[name] = (fracs, qvals)
        results[name] = {
            "AUUC": round(auuc(fracs, qvals), 3),
            "mean_predicted_ite": round(float(scores.mean()), 5),
        }
        print(f"{name}: AUUC={results[name]['AUUC']}, mean ITE={results[name]['mean_predicted_ite']}")

    results_df = pd.DataFrame(results).T
    results_df.to_csv(f"{OUT_DIR}/uplift_model_comparison.csv")
    print("\n=== Uplift Model Comparison (AUUC on held-out test set) ===")
    print(results_df)

    best_model_name = results_df.drop(index="Random targeting (baseline)")["AUUC"].astype(float).idxmax()
    print(f"\nBest uplift model by AUUC: {best_model_name}")

    # The user can explicitly choose which uplift model is treated as "the"
    # model downstream (policy simulation, LLM explanations, dashboard
    # default view) instead of always taking the highest-AUUC one. All 3
    # are always trained and compared regardless -- this only changes which
    # one's scores get used for the "official" recommendation. Read from
    # model_choice.json, written by the orchestrator; absent or "auto"
    # falls back to the AUUC-based pick.
    model_choice_path = ROOT / "data" / "model_choice.json"
    uplift_choice = "auto"
    if model_choice_path.exists():
        with open(model_choice_path) as f:
            uplift_choice = json.load(f).get("uplift_model", "auto")

    if uplift_choice != "auto" and uplift_choice in model_scores and uplift_choice != "Random targeting (baseline)":
        best_model_name = uplift_choice
        print(f"User-selected uplift model: {best_model_name} "
              f"(AUUC={results[best_model_name]['AUUC']}, not necessarily the highest-AUUC model)")

    # --- Qini curves ---
    plt.figure(figsize=(8, 6))
    for name, (fracs, qvals) in qini_results.items():
        plt.plot(fracs * 100, qvals, label=f"{name} (AUUC={results[name]['AUUC']})", marker="o", markersize=3)
    plt.xlabel("% of customers targeted (ranked by predicted uplift)")
    plt.ylabel("Cumulative incremental visits gained")
    plt.title("Qini Curve: Uplift Model Comparison (real Hillstrom data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/04_qini_curve.png", dpi=130)
    plt.close()

    # --- ITE distribution for the best model (Causal Forest, typically) ---
    best_scores = model_scores[best_model_name]
    plt.figure(figsize=(7, 5))
    plt.hist(best_scores, bins=50, color="#55A868")
    plt.axvline(0, color="k", linestyle="--")
    plt.title(f"Distribution of Estimated ITE ({best_model_name})")
    plt.xlabel("Estimated treatment effect on P(visit)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/05_ite_distribution.png", dpi=130)
    plt.close()

    # --- Save per-customer scored test set for downstream policy simulation ---
    scored = df.iloc[idx_test].copy()
    scored["ite_t_learner"] = ite_t
    scored["ite_x_learner"] = ite_x
    scored["ite_causal_forest"] = ite_cf
    scored.to_csv(f"{OUT_DIR}/scored_customers.csv", index=False)

    with open(f"{OUT_DIR}/best_uplift_model.txt", "w") as f:
        f.write(best_model_name)

    print(f"\nSaved -> {OUT_DIR}/uplift_model_comparison.csv, scored_customers.csv")
    print(f"Saved -> {FIG_DIR}/04_qini_curve.png, 05_ite_distribution.png")


if __name__ == "__main__":
    main()
