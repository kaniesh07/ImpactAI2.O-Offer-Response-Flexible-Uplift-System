# ImpactAI — User Manual

## 1. What this is

A causal uplift modeling system for campaign targeting: instead of predicting
"who's likely to respond," it estimates "who responds *because* they were
targeted," and turns that into a concrete campaign recommendation with an
ROI estimate.

## 2. Quick start (local)

```bash
git clone <your repo>   # or unzip the delivered project
cd impactai
pip install -r requirements.txt
python3 src/00_orchestrator.py       # runs the default Hillstrom dataset, ~2-3 min
streamlit run app.py                 # opens the dashboard at localhost:8501
```

No configuration is required for this to work. Google Sign-In and real-LLM
explanations are both optional (see sections 6 and 7).

## 3. Running on your own dataset

**From the dashboard:** go to the **Upload Dataset** page, upload a CSV,
confirm or override the auto-detected column roles, choose your models and
explanation engine, and click Run.

**From the command line:**
```bash
python3 src/00_orchestrator.py --input my_data.csv \
    --treatment_col promo --outcome_col purchased \
    --revenue_col order_value --dataset_name "My Campaign"
```

### What your CSV needs
- A treatment/control column (binary, or a multi-category campaign column —
  it gets auto-collapsed to binary)
- A binary outcome column (did the thing happen or not)
- A few feature columns (numeric or categorical)
- Optional: a revenue column, an ID column

Column roles are auto-detected from name keywords
(`treat/segment/promo/campaign` for treatment, `visit/convert/purchase/
click/churn` for outcome). If detection gets it wrong, override it manually
in the dropdowns before running.

**Size limit: 100MB per upload.** For larger files, downsample first
(`df.sample(n=100000)`) or run via the CLI directly (no upload-transport
limit there, only your machine's own resources).

## 4. Choosing models

Every run always trains all 4 baseline classifiers (Logistic Regression,
Decision Tree, Random Forest, Gradient Boosting) and all 3 causal models
(T-Learner, X-Learner, Causal Forest) — nothing gets skipped. What you
choose is which one becomes "the" model for the recommendation:

- **CLI:** `--baseline_model "Decision Tree" --uplift_model "Causal Forest"`
  (omit, or pass `auto`, to let the pipeline pick the best-scoring one)
- **Dashboard:** dropdowns on the Upload Dataset page
- **Live, no rerun needed:** the sidebar's "View using model" selector
  instantly switches which model's scores drive the Overview, Model
  Comparison, Customer Explorer, and Policy Simulator pages — since all 3
  causal models are always scored for every customer already.

Note: the LLM Explanations page and the staged/released policy
recommendation always reflect whichever model was chosen at actual
pipeline-run time (the "official" record) — the live switcher doesn't
retroactively regenerate those.

## 5. Running it asynchronously (Job Queue)

Every run button has two options:
- **"Run now"** — blocks until done (1-3 minutes), shows results immediately.
- **"Queue for background processing"** — returns instantly with a job ID.

Queued jobs only get processed if a worker is running separately:
```bash
python3 src/worker.py            # runs forever, processing the queue
python3 src/worker.py --once     # processes one job then exits
```
Check job status on the **Job Queue** page. This lets many people submit
runs without the web app ever blocking or rejecting requests — jobs queue
and wait their turn instead. See the Limitations section of the system
audit for the honest scope of what this does and doesn't solve.

## 6. Explanation engine (LLM choice)

Three options, selectable per run:
- **Template narrator** (default) — deterministic, free, fully offline.
  No external calls at all.
- **Local LLM (Ollama)** — genuinely private, free, offline, but requires
  you to install and run Ollama (ollama.com) yourself:
  ```bash
  ollama pull llama3.2
  ollama serve
  ```
  If Ollama isn't reachable when the pipeline runs, it automatically falls
  back to the template narrator — this never breaks a run.
- **Cloud LLM (Claude API)** — requires your own Anthropic API key, entered
  per-run in the UI (never saved to disk). Billed to your own account. Also
  falls back to the template narrator if the call fails for any reason.

The `generation_source` field on every explanation always honestly reports
which engine actually produced that text.

## 7. Google Sign-In (optional)

Off by default — the app runs fully unauthenticated with zero setup. To
enable it (adds per-user run history), see `AUTH_SETUP.md`. Requires you to
create your own Google OAuth credentials; there's no way around this, it's
inherent to how OAuth works.

## 8. Dashboard pages, at a glance

| Page | What it shows |
|---|---|
| Overview | Headline metrics, uplift distribution, portfolio recommendation |
| Model Comparison | All baseline + causal models, side by side, with AUUC/Qini |
| Customer Explorer | Filterable table of every scored customer |
| Policy Simulator | Live ROI simulation, adjustable cost/revenue assumptions |
| LLM Explanations | Grounded natural-language explanations, sample customers |
| Pipeline Health | Run log, stage timings, approval-gate status |
| Upload Dataset | Run the pipeline on any CSV |
| Job Queue | Monitor async job submissions |
| Run History (Memory) | Every past run, comparable, filterable by user |

## 9. Approving a recommendation

Every completed run's recommendation sits in a STAGED state until
explicitly approved — nothing is meant to reach a downstream campaign
system automatically. To approve:
```python
import sys; sys.path.insert(0, 'src')
from importlib import import_module
orch = import_module('00_orchestrator')
orch.approve_and_release('your_name')
```
Check `outputs/campaign_recommendation_RELEASED.json` afterward.

## 10. Troubleshooting

- **"Another pipeline run is currently in progress"** — only one run can
  use the shared `data/`/`outputs/` directories at a time. Wait, or use the
  Job Queue to submit for later instead.
- **Upload rejected as too large** — 100MB hard limit. Downsample your CSV.
- **A queued job stays "QUEUED" forever** — no worker process is running.
  Start one: `python3 src/worker.py`.
- **Explanations all say "Generated by: template"** even though you picked
  Ollama/Claude — check the terminal/job log for the `[fallback]` message
  explaining why (server unreachable, missing/invalid API key, etc.)
- **Sign-in button doesn't appear** — Google auth isn't configured; see
  `AUTH_SETUP.md`. The app works fine without it.
