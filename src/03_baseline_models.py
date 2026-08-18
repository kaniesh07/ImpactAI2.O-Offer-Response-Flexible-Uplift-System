"""
ImpactAI - Baseline Predictive Modeling Module

Trains and compares traditional supervised models (Logistic Regression,
Decision Tree, Random Forest, Gradient Boosting) to predict customer
response (visit). This answers "who is likely to purchase/visit" --
the CORRELATIONAL question -- establishing the baseline that causal
uplift modeling (04) will be benchmarked against.
"""

import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
import json
import sys
sys.path.insert(0, str(SRC_DIR))
from schema_config import load_config

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, roc_curve

DATA_PATH = str(ROOT / "data" / "dataset_clean.csv")
FIG_DIR = str(ROOT / "figures")
OUT_DIR = str(ROOT / "outputs")

CFG = load_config()
NUM_FEATURES = CFG["numeric_features"]
CAT_FEATURES = CFG["categorical_features"]
TARGET = CFG["outcome_col"]

def build_preprocessor():
    transformers = []
    if NUM_FEATURES:
        transformers.append(("num", "passthrough", NUM_FEATURES))
    if CAT_FEATURES:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES))
    return ColumnTransformer(transformers)

def main():
    df = pd.read_csv(DATA_PATH)
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {
            "clf__C": [0.1, 1.0, 10.0]
        }),
        "Decision Tree": (DecisionTreeClassifier(random_state=42), {
            "clf__max_depth": [4, 6, 8],
            "clf__min_samples_leaf": [50, 100]
        }),
        "Random Forest": (RandomForestClassifier(random_state=42, n_jobs=-1), {
            "clf__n_estimators": [200],
            "clf__max_depth": [6, 10],
            "clf__min_samples_leaf": [20, 50]
        }),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=42), {
            "clf__n_estimators": [150],
            "clf__max_depth": [2, 3],
            "clf__learning_rate": [0.05, 0.1]
        }),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results = []
    fitted = {}
    roc_data = {}

    for name, (estimator, grid) in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("clf", estimator)
        ])
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        fitted[name] = best

        proba = best.predict_proba(X_test)[:, 1]
        pred = best.predict(X_test)

        auc = roc_auc_score(y_test, proba)
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_data[name] = (fpr, tpr, auc)

        results.append({
            "model": name,
            "best_params": gs.best_params_,
            "test_auc": round(auc, 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "test_recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "test_f1": round(f1_score(y_test, pred, zero_division=0), 4),
        })
        print(f"[{name}] best_params={gs.best_params_} | AUC={auc:.4f}")

    results_df = pd.DataFrame(results).sort_values("test_auc", ascending=False)
    results_df.to_csv(f"{OUT_DIR}/baseline_model_comparison.csv", index=False)
    print("\n=== Baseline Model Comparison ===")
    print(results_df.to_string(index=False))

    # All 4 models are always trained and compared -- but the user can
    # explicitly choose which one is treated as "the" baseline model
    # (used for the feature-importance plot) instead of always taking the
    # highest-AUC one. This is read from model_choice.json, written by the
    # orchestrator; absent or "auto" falls back to the AUC-based pick.
    model_choice_path = ROOT / "data" / "model_choice.json"
    baseline_choice = "auto"
    if model_choice_path.exists():
        with open(model_choice_path) as f:
            baseline_choice = json.load(f).get("baseline_model", "auto")

    if baseline_choice != "auto" and baseline_choice in fitted:
        best_model_name = baseline_choice
        print(f"\nUser-selected baseline model: {best_model_name} "
              f"(AUC={results_df[results_df['model'] == best_model_name]['test_auc'].values[0]:.4f}, "
              f"not necessarily the highest-AUC model)")
    else:
        best_model_name = results_df.iloc[0]["model"]
        print(f"\nBest baseline model by test AUC: {best_model_name}")

    # ROC curve plot
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Baseline Models: ROC Curve Comparison (predicting {TARGET})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/02_baseline_roc_curves.png", dpi=130)
    plt.close()

    # Feature importance / coefficient plot for the CHOSEN model (respects
    # the user's selection if one was made, not always Gradient Boosting/RF)
    chosen_model = fitted[best_model_name]
    feat_names = list(NUM_FEATURES)
    if CAT_FEATURES:
        ohe = chosen_model.named_steps["prep"].named_transformers_["cat"]
        feat_names += list(ohe.get_feature_names_out(CAT_FEATURES))

    clf = chosen_model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        plot_title = f"Feature Importance ({best_model_name}) - Predicting {TARGET}"
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_).ravel()
        plot_title = f"|Coefficient| Magnitude ({best_model_name}) - Predicting {TARGET}"
    else:
        importances = np.zeros(len(feat_names))
        plot_title = f"Feature Importance not available for {best_model_name}"
    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=True)

    plt.figure(figsize=(8, 6))
    plt.barh(imp_df["feature"], imp_df["importance"], color="#4C72B0")
    plt.title(plot_title)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/03_feature_importance.png", dpi=130)
    plt.close()

    with open(f"{OUT_DIR}/baseline_summary.json", "w") as f:
        json.dump({
            "best_model": best_model_name,
            "results": results,
        }, f, indent=2, default=str)

    print(f"\nSaved -> {OUT_DIR}/baseline_model_comparison.csv, baseline_summary.json")
    print(f"Saved -> {FIG_DIR}/02_baseline_roc_curves.png, 03_feature_importance.png")

if __name__ == "__main__":
    main()
