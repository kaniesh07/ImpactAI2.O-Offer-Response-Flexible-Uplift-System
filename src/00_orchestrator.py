"""
ImpactAI - Pipeline Orchestrator

Implements the architecture recommendations from the project review, PLUS
two later additions:

  Explicit workflow orchestration (this file; each stage is a subprocess
    with a defined I/O contract -- reads fixed input paths, writes fixed
    output paths, nothing implicit)
  Well-defined module interfaces (each stage only touches its own inputs/
    outputs under data/ and outputs/, listed in STAGES below)
  Reliability with graceful fallbacks (each stage is wrapped in try/except;
    a failed stage is logged and the orchestrator halts rather than silently
    continuing on corrupt state)
  Logging and observability (structured JSON log per run, per-stage timing
    and status, written to outputs/pipeline_run_log.json)
  Approval gate before final campaign recommendations (the policy +
    explanation outputs are written to a STAGING file; a human must run
    `approve_and_release()` -- simulating a manager sign-off -- before they
    are copied to the RELEASED file that a real campaign system would read)
  ANY-CSV INPUT: pass --input <path.csv> to run the full pipeline on any
    campaign dataset, not just the built-in Hillstrom one. Column roles are
    auto-inferred (schema_config.py) and can be overridden via CLI flags.
  MEMORY / RUN REGISTRY: every completed run is preserved (not overwritten)
    under runs/<run_id>/, and summarized in runs/registry.json, so the system
    remembers every dataset it has ever been run on and lets you compare
    results across runs later (see the Streamlit "Run History" page).

USAGE:
  python3 00_orchestrator.py                          # default: Hillstrom
  python3 00_orchestrator.py --input my_data.csv \\
      --treatment_col promo --outcome_col purchased   # any custom CSV
"""

import os
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
import shutil

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "outputs"
DATA = ROOT / "data"
RUNS = ROOT / "runs"

STAGES = [
    ("preprocessing_eda",    "02_preprocessing_eda.py"),
    ("baseline_models",      "03_baseline_models.py"),
    ("uplift_modeling",      "04_uplift_modeling.py"),
    ("policy_simulation",    "05_policy_simulation.py"),
    ("llm_explanations",     "06_llm_explanations.py"),
]


def _run_stage(stage_name, cmd, log, timeout=900):
    print(f"\n{'='*70}\nSTAGE: {stage_name}\n{'='*70}")
    t0 = time.time()
    entry = {"stage": stage_name, "cmd": " ".join(cmd)}
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
        entry["duration_sec"] = round(time.time() - t0, 2)
        entry["returncode"] = result.returncode
        entry["stdout_tail"] = result.stdout[-1500:]
        if result.returncode != 0:
            entry["status"] = "FAILED"
            entry["stderr_tail"] = result.stderr[-1500:]
            log["stages"].append(entry)
            log["run_status"] = "HALTED_ON_FAILURE"
            _write_log(log)
            print(f"!! Stage '{stage_name}' FAILED. Halting pipeline (fail-fast, no silent continuation).")
            # Print BOTH streams: many scripts report their real error via a
            # print() + sys.exit(1) (stdout), not a raised exception (stderr),
            # so showing only stderr can hide the actual cause entirely.
            if result.stdout.strip():
                print("--- stdout (may contain the real error message) ---")
                print(result.stdout[-1500:])
            if result.stderr.strip():
                print("--- stderr ---")
                print(result.stderr[-1500:])
            else:
                print("--- stderr: (empty) ---")
            return False
        entry["status"] = "SUCCESS"
        print(result.stdout[-800:])
    except subprocess.TimeoutExpired:
        entry["status"] = "TIMEOUT"
        entry["duration_sec"] = round(time.time() - t0, 2)
        log["stages"].append(entry)
        log["run_status"] = "HALTED_ON_TIMEOUT"
        _write_log(log)
        print(f"!! Stage '{stage_name}' TIMED OUT. Halting pipeline.")
        return False
    log["stages"].append(entry)
    return True


VALID_BASELINE_MODELS = {"auto", "Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}
VALID_UPLIFT_MODELS = {"auto", "T-Learner", "X-Learner", "Causal Forest"}

LOCK_PATH = None  # set below once ROOT is known


class PipelineBusyError(RuntimeError):
    """Raised when a run is requested while another run is already using the
    shared data/ and outputs/ directories. Every pipeline stage reads and
    writes a small set of FIXED paths (data/dataset.csv, outputs/*.csv,
    etc.) with no per-run isolation -- two runs executing at the same time
    would silently read/write the same files and corrupt each other's
    results. This lock turns that failure mode from silent data corruption
    into a clear, immediate error instead."""
    pass


def acquire_run_lock(timeout_sec=5):
    import time as _time
    lock_path = ROOT / ".pipeline.lock"
    deadline = _time.time() + timeout_sec
    while True:
        try:
            # O_CREAT|O_EXCL is atomic even across processes/OSes -- this is
            # the actual mutual-exclusion mechanism, not just an advisory flag.
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock_path
        except FileExistsError:
            if _time.time() > deadline:
                raise PipelineBusyError(
                    "Another pipeline run is currently in progress (data/ and outputs/ "
                    "are shared, unpartitioned working directories -- see the Limitations "
                    "section of the system audit). Wait for it to finish, or remove "
                    f"{lock_path} manually if a previous run crashed without cleaning up."
                )
            _time.sleep(0.5)


def release_run_lock(lock_path):
    try:
        os.remove(lock_path)
    except FileNotFoundError:
        pass


def run_pipeline(input_csv=None, treatment_col=None, outcome_col=None,
                  revenue_col=None, id_col=None, dataset_name=None,
                  cost_per_treatment=None, baseline_model="auto", uplift_model="auto",
                  lock_timeout_sec=5, submitted_by=None, llm_mode="template"):
    if baseline_model not in VALID_BASELINE_MODELS:
        raise ValueError(f"baseline_model must be one of {VALID_BASELINE_MODELS}, got {baseline_model!r}")
    if uplift_model not in VALID_UPLIFT_MODELS:
        raise ValueError(f"uplift_model must be one of {VALID_UPLIFT_MODELS}, got {uplift_model!r}")
    if llm_mode not in {"template", "ollama", "claude"}:
        raise ValueError(f"llm_mode must be one of template/ollama/claude, got {llm_mode!r}")

    # See PipelineBusyError docstring: data/ and outputs/ are shared, fixed
    # paths with no per-run isolation, so only one run may proceed at a time.
    lock_path = acquire_run_lock(timeout_sec=lock_timeout_sec)
    try:
        return _run_pipeline_locked(
            input_csv, treatment_col, outcome_col, revenue_col, id_col,
            dataset_name, cost_per_treatment, baseline_model, uplift_model, submitted_by, llm_mode,
        )
    finally:
        release_run_lock(lock_path)


def _run_pipeline_locked(input_csv, treatment_col, outcome_col, revenue_col, id_col,
                          dataset_name, cost_per_treatment, baseline_model, uplift_model,
                          submitted_by=None, llm_mode="template"):
    log = {"run_started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": []}

    # Write the user's model choices where stages 03 and 04 will read them.
    # "auto" (the default) preserves the original behavior: pick the
    # highest-AUC/AUUC model automatically. Any other value pins that
    # specific model as the one used downstream, even if it isn't the best
    # performer -- e.g. to compare a Decision Tree's interpretability against
    # a Gradient Boosting model's accuracy, or to force Causal Forest even
    # when T-Learner narrowly wins on AUUC.
    DATA.mkdir(exist_ok=True)
    with open(DATA / "model_choice.json", "w") as f:
        json.dump({"baseline_model": baseline_model, "uplift_model": uplift_model, "llm_mode": llm_mode}, f, indent=2)
    print(f"Model choice: baseline={baseline_model}, uplift={uplift_model}, llm_mode={llm_mode}")

    # --- Stage 1: data acquisition (default Hillstrom, or any custom CSV) ---
    if input_csv:
        overrides = {k: v for k, v in {
            "treatment_col": treatment_col, "outcome_col": outcome_col,
            "revenue_col": revenue_col, "id_col": id_col,
            "dataset_name": dataset_name, "cost_per_treatment": cost_per_treatment,
        }.items() if v is not None}
        overrides_path = DATA / "_overrides_tmp.json"
        with open(overrides_path, "w") as f:
            json.dump(overrides, f)
        cmd = [sys.executable, str(SRC / "01_load_custom_data.py"), str(input_csv), str(overrides_path)]
    else:
        cmd = [sys.executable, str(SRC / "01_fetch_data.py")]

    if not _run_stage("data_acquisition", cmd, log):
        return log

    # --- Stages 2-6 ---
    for stage_name, script in STAGES:
        if not _run_stage(stage_name, [sys.executable, str(SRC / script)], log):
            return log

    log["run_status"] = "SUCCESS"
    log["run_finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    log["baseline_model_choice"] = baseline_model
    log["uplift_model_choice"] = uplift_model
    log["submitted_by"] = submitted_by or "anonymous"
    log["llm_mode"] = llm_mode
    _write_log(log)
    print(f"\n{'='*70}\nPIPELINE COMPLETE -- all {len(STAGES) + 1} stages succeeded.\n{'='*70}")

    stage_final_gate(log)
    remember_run(log)
    return log


def _write_log(log):
    with open(OUT / "pipeline_run_log.json", "w") as f:
        json.dump(log, f, indent=2)


def stage_final_gate(log):
    """APPROVAL GATE: campaign recommendations are written to a STAGING
    location, never directly to a 'released' location a downstream campaign
    system would consume. A human (or an authorized upstream system) must
    explicitly call approve_and_release() below."""
    staging = {
        "policy_recommendation": str(OUT / "policy_comparison_summary.csv"),
        "customer_level_scores": str(OUT / "scored_customers.csv"),
        "sample_explanations": str(OUT / "sample_llm_explanations.csv"),
        "status": "PENDING_HUMAN_APPROVAL",
        "staged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(OUT / "campaign_recommendation_STAGING.json", "w") as f:
        json.dump(staging, f, indent=2)
    print("\n[APPROVAL GATE] Campaign recommendations staged for review at:")
    print(f"  {OUT / 'campaign_recommendation_STAGING.json'}")
    print("  Call approve_and_release() to authorize release to production.")


def approve_and_release(approver_name="marketing_manager"):
    """Simulates the human sign-off step. In production this would be a UI
    button click or a Slack approval workflow, not a Python function call --
    but the CONTRACT (nothing reaches production without this call) is the
    same guardrail either way."""
    staging_path = OUT / "campaign_recommendation_STAGING.json"
    if not staging_path.exists():
        raise RuntimeError("No staged recommendation found -- run the pipeline first.")
    with open(staging_path) as f:
        staging = json.load(f)
    staging["status"] = "APPROVED"
    staging["approved_by"] = approver_name
    staging["approved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    released_path = OUT / "campaign_recommendation_RELEASED.json"
    with open(released_path, "w") as f:
        json.dump(staging, f, indent=2)
    print(f"[APPROVED] Recommendation released by {approver_name} -> {released_path}")
    return staging



# MEMORY: every completed run is preserved under runs/<run_id>/ and summarized
# in runs/registry.json, instead of each new run silently overwriting the
# last one's results.

def remember_run(log):
    import pandas as pd

    RUNS.mkdir(exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS / run_id
    run_dir.mkdir(exist_ok=True)

    shutil.copytree(OUT, run_dir / "outputs", dirs_exist_ok=True)
    shutil.copytree(ROOT / "figures", run_dir / "figures", dirs_exist_ok=True)
    if (DATA / "run_config.json").exists():
        shutil.copy(DATA / "run_config.json", run_dir / "run_config.json")

    dataset_name = "Unknown"
    if (DATA / "dataset_name.txt").exists():
        dataset_name = (DATA / "dataset_name.txt").read_text().strip()

    summary = {"run_id": run_id, "dataset_name": dataset_name,
               "submitted_by": log.get("submitted_by", "anonymous"),
               "llm_mode": log.get("llm_mode", "template"),
               "baseline_model_choice": log.get("baseline_model_choice", "auto"),
               "uplift_model_choice": log.get("uplift_model_choice", "auto"),
               "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        df = pd.read_csv(DATA / "dataset.csv")
        summary["n_rows"] = int(len(df))
    except Exception:
        summary["n_rows"] = None
    try:
        with open(OUT / "baseline_summary.json") as f:
            baseline_summary = json.load(f)
        chosen_baseline = baseline_summary["best_model"]
        baseline = pd.read_csv(OUT / "baseline_model_comparison.csv")
        chosen_row = baseline[baseline["model"] == chosen_baseline].iloc[0]
        summary["best_baseline_model"] = chosen_baseline
        summary["best_baseline_auc"] = float(chosen_row["test_auc"])
    except Exception:
        pass
    try:
        with open(OUT / "best_uplift_model.txt") as f:
            summary["best_uplift_model"] = f.read().strip()
        uplift = pd.read_csv(OUT / "uplift_model_comparison.csv", index_col=0)
        summary["best_uplift_auuc"] = float(uplift.loc[summary["best_uplift_model"], "AUUC"])
        summary["random_baseline_auuc"] = float(uplift.loc["Random targeting (baseline)", "AUUC"])
    except Exception:
        pass
    try:
        policy = pd.read_csv(OUT / "policy_comparison_summary.csv")
        blanket = policy[policy["policy"].str.startswith("A)")].iloc[0]
        optimal = policy[policy["policy"].str.startswith("D)")].iloc[0]
        summary["blanket_roi_pct"] = float(blanket["roi_pct"])
        summary["optimal_roi_pct"] = float(optimal["roi_pct"])
        summary["roi_lift_pp"] = round(summary["optimal_roi_pct"] - summary["blanket_roi_pct"], 2)
    except Exception:
        pass

    registry_path = RUNS / "registry.json"
    registry = []
    if registry_path.exists():
        with open(registry_path) as f:
            registry = json.load(f)
    registry.append(summary)
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)

    print(f"\n[MEMORY] Run '{run_id}' saved -> {run_dir}")
    print(f"[MEMORY] Registry now has {len(registry)} remembered run(s) -> {registry_path}")
    return summary


def list_runs():
    """Convenience accessor for the Streamlit 'Run History' page and for
    quick CLI inspection: returns every run the system remembers."""
    registry_path = RUNS / "registry.json"
    if not registry_path.exists():
        return []
    with open(registry_path) as f:
        return json.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ImpactAI pipeline orchestrator")
    parser.add_argument("--input", help="Path to a custom campaign CSV (default: built-in Hillstrom dataset)")
    parser.add_argument("--treatment_col", default=None)
    parser.add_argument("--outcome_col", default=None)
    parser.add_argument("--revenue_col", default=None)
    parser.add_argument("--id_col", default=None)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--cost_per_treatment", type=float, default=None)
    parser.add_argument("--baseline_model", default="auto", choices=sorted(VALID_BASELINE_MODELS),
                         help="Which baseline classifier to use as 'the' model (default: auto = highest AUC)")
    parser.add_argument("--uplift_model", default="auto", choices=sorted(VALID_UPLIFT_MODELS),
                         help="Which uplift estimator to use as 'the' model (default: auto = highest AUUC)")
    parser.add_argument("--submitted_by", default=None, help="User identity (email) attributed to this run, for per-user memory")
    parser.add_argument("--llm_mode", default="template", choices=["template", "ollama", "claude"],
                         help="Explanation engine: 'template' (default, free, offline, deterministic), "
                              "'ollama' (local LLM via a running Ollama server), "
                              "'claude' (cloud LLM via Anthropic API, requires ANTHROPIC_API_KEY)")
    args = parser.parse_args()

    try:
        result_log = run_pipeline(
            input_csv=args.input, treatment_col=args.treatment_col,
            outcome_col=args.outcome_col, revenue_col=args.revenue_col,
            id_col=args.id_col, dataset_name=args.dataset_name,
            cost_per_treatment=args.cost_per_treatment,
            baseline_model=args.baseline_model, uplift_model=args.uplift_model,
            submitted_by=args.submitted_by, llm_mode=args.llm_mode,
        )
    except PipelineBusyError as e:
        print(f"\nFAILED (pipeline busy): {e}")
        sys.exit(1)

    # CRITICAL: without this, a failed pipeline still exits with code 0,
    # which makes any caller using subprocess.run() (e.g. the Streamlit
    # "Upload Dataset" page) incorrectly think the run succeeded, since it
    # only checks returncode. Propagate the real status.
    if result_log.get("run_status") != "SUCCESS":
        print(f"\nOrchestrator exiting with failure status: {result_log.get('run_status')}")
        sys.exit(1)
