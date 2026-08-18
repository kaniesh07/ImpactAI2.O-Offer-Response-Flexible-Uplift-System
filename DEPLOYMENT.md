# ImpactAI — Deployment Guide

This project ships two web front-ends on top of the same pipeline outputs,
the pipeline works on ANY campaign dataset (not just Hillstrom), it
remembers every run it has ever done, and the user can choose exactly
which model — baseline or causal — gets used, instead of always taking
the automatically "best" one.

## New: user-selectable models
All 4 baseline classifiers (Logistic Regression, Decision Tree, Random
Forest, Gradient Boosting) and all 3 uplift estimators (T-Learner,
X-Learner, Causal Forest) are ALWAYS trained and compared, every run —
choosing a model never skips training the others. What changes is which
one is treated as "the" model for the feature-importance plot, the policy
recommendation, and the dashboard's default view.

- **From the command line:**
  ```bash
  python3 src/00_orchestrator.py --baseline_model "Decision Tree" --uplift_model "Causal Forest"
  ```
  Omit either flag (or pass `auto`) to fall back to automatic best-by-metric
  selection, same as before.
- **From the Streamlit app:** the Upload Dataset page has two dropdowns
  ("Baseline model" / "Uplift model") next to the run button — pick
  specific models or leave on "auto". There's also a no-upload-needed
  expander to rerun the built-in Hillstrom dataset with different model
  choices.
- **Live, no-rerun switching:** the sidebar has a "🔀 View using model"
  selector that instantly switches the Overview, Model Comparison,
  Customer Explorer, and Policy Simulator pages between T-Learner,
  X-Learner, and Causal Forest — since all three are always scored for
  every customer, this needs no pipeline rerun. The LLM Explanations page
  and the staged/released policy recommendation still reflect whichever
  model was chosen at actual pipeline-run time (that's the "official"
  record); the app clearly flags when you're viewing a different model
  live than the official one.
- Verified: forced a non-optimal choice on both counts (Decision Tree
  baseline at 0.6185 AUC when Logistic Regression scored higher; X-Learner
  uplift model when T-Learner actually won on AUUC) and confirmed the
  downstream numbers (sleeping-dog count, average uplift, ROI) genuinely
  changed to match the forced model — not just the label.

## New: any-CSV support + memory
- **Upload Dataset** page (in the Streamlit app): upload any campaign CSV,
  confirm or override the auto-detected treatment/outcome/revenue/ID
  columns, pick your models (or leave on auto), and run the full pipeline
  on it directly from the browser.
- **Run History (Memory)** page: every completed run is preserved under
  `runs/<run_id>/` (never overwritten) and summarized in
  `runs/registry.json`, including which model was requested vs. actually
  used. Compare ROI lift, best models, and AUUC across every dataset the
  system has ever been run on, and browse any past run's figures.
- From the command line, the same thing:
  ```bash
  python3 src/00_orchestrator.py --input my_data.csv \
      --treatment_col promo --outcome_col purchased \
      --revenue_col order_value --dataset_name "My Campaign"
  ```
  Any column not passed is auto-inferred; the script exits with a clear
  error rather than guessing if it can't confidently find a treatment or
  outcome column.
- Verified on two real datasets with completely different schemas: the
  built-in Hillstrom email dataset and the real Starbucks promotion
  dataset (`Promotion` Yes/No, `purchase`, abstract `V1`-`V7` features, no
  revenue column) — both ran clean end-to-end with zero code changes.

## Option A — Streamlit app (interactive, recommended)
`app.py` — live filtering, an adjustable ROI simulator, customer explorer,
dataset upload, model choice (both pipeline-level and live-switchable),
run history, and a pipeline health monitor. Reuses the CSV/JSON files the
pipeline already wrote in `outputs/`; no retraining needed to serve the
live view, though the Upload Dataset page will kick off a real pipeline
run (1-3 minutes) when you use it.

**Run locally:**
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501

**Deploy for free (Streamlit Community Cloud):**
1. Push this whole folder (`app.py`, `requirements.txt`, `outputs/`, `data/`) to a public (or private, on paid tiers) GitHub repo.
2. Go to https://share.streamlit.io, sign in with GitHub, click "New app".
3. Point it at the repo, branch, and `app.py`. Deploy.
4. You get a public URL (`<name>.streamlit.app`) in a couple of minutes.

**Other hosts that work the same way:** Hugging Face Spaces (Streamlit SDK),
Render, Railway, or your own server behind `streamlit run app.py --server.port $PORT --server.headless true`.

Verified in this build: all 6 pages execute with zero exceptions
(checked via `streamlit.testing.v1.AppTest`) and the server responds `ok`
on `/_stcore/health`.

## Option B — Static HTML/CSS site (read-only, zero backend)
`static_site/index.html` — a single self-contained page with the headline
metrics, model comparison tables, and all result figures embedded as
static images. No Python runtime needed at serve time.

**Deploy for free (GitHub Pages):**
1. Push the `static_site/` folder to a GitHub repo.
2. Repo Settings → Pages → Deploy from branch → select the branch/folder.
3. You get a public URL (`<user>.github.io/<repo>`) in a minute or two.

Also works as-is on Netlify, Vercel, Cloudflare Pages, or any static file
host — just drag-and-drop the `static_site/` folder.

**Trade-off vs. the Streamlit app:** the static site cannot re-score new
customers or adjust ROI assumptions live — it only displays the numbers
computed at pipeline run time. If you need live scoring without Python,
you'd need to add a small backend API (e.g. FastAPI) for the static
frontend to call; that's a natural next step but out of scope here.

## Updating either site after re-running the pipeline
Both front-ends read from `outputs/` and `figures/`. After a fresh
`python3 src/00_orchestrator.py` run, just re-deploy (or refresh, for
Streamlit Cloud which redeploys automatically on git push) — no code
changes required in `app.py` or `index.html`.
