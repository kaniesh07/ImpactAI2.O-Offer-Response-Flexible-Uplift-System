"""
ImpactAI - Interactive Decision Support Dashboard (Streamlit)

Run locally:   streamlit run app.py
Deploy free:   push this repo to GitHub, then deploy on
               https://share.streamlit.io (Streamlit Community Cloud) --
               point it at app.py, add a requirements.txt (see below).

This app is schema-driven: it reads data/run_config.json (written by
schema_config.py) to know which columns are the treatment, outcome, revenue,
and feature columns, so it works on the built-in Hillstrom dataset AND on
any custom CSV uploaded via the "Upload Dataset" page -- no code changes
needed to point it at a different campaign dataset.

It also has memory: every full pipeline run is preserved under runs/<run_id>/
and summarized in runs/registry.json (see 00_orchestrator.py). The "Run
History" page lets you browse and compare every dataset this system has
ever been run on, not just the most recent one.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="ImpactAI | Causal Uplift Dashboard", page_icon="📈", layout="wide")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "outputs"
DATA_RAW_DIR = ROOT / "data"
SRC_DIR = ROOT / "src"
RUNS_DIR = ROOT / "runs"
UPLOADS_DIR = ROOT / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))



# Google Sign-In (optional, gracefully degrades if not configured)

# Uses Streamlit's native OIDC auth (st.login/st.logout/st.user), added in
# Streamlit 1.42+. This requires the DEPLOYER to create their own Google
# OAuth client (Google Cloud Console -> APIs & Services -> Credentials) and
# populate .streamlit/secrets.toml -- see AUTH_SETUP.md. There is no way to
# make this work without real Google OAuth credentials belonging to the
# deployer; that is inherent to OAuth, not a shortcut I can bypass.
#
# If auth isn't configured (e.g. local dev, this sandbox, or a deployer who
# hasn't set it up yet), the app runs in unauthenticated mode instead of
# crashing -- every feature still works, it just won't have per-user memory.
def _auth_configured():
    try:
        return "auth" in st.secrets and "google" in st.secrets.get("auth", {})
    except Exception:
        return False

AUTH_CONFIGURED = _auth_configured()
CURRENT_USER_EMAIL = None

if AUTH_CONFIGURED:
    if not st.user.is_logged_in:
        st.title("📈 ImpactAI")
        st.write("Sign in to continue. Your run history will be tied to your Google account.")
        if st.button("Sign in with Google", type="primary"):
            st.login("google")
        st.stop()
    else:
        CURRENT_USER_EMAIL = st.user.email



# Data loading -- schema-driven, cache-busted after a new pipeline run


@st.cache_data
def load_data(_cache_key):
    scored = pd.read_csv(DATA_DIR / "scored_customers.csv")
    policy_sweep = pd.read_csv(DATA_DIR / "policy_sweep.csv")
    policy_summary = pd.read_csv(DATA_DIR / "policy_comparison_summary.csv")
    uplift_cmp = pd.read_csv(DATA_DIR / "uplift_model_comparison.csv", index_col=0)
    baseline_cmp = pd.read_csv(DATA_DIR / "baseline_model_comparison.csv")
    explanations = pd.read_csv(DATA_DIR / "sample_llm_explanations.csv")
    with open(DATA_DIR / "portfolio_summary_text.txt") as f:
        portfolio_text = f.read()
    with open(DATA_DIR / "pipeline_run_log.json") as f:
        run_log = json.load(f)
    with open(DATA_DIR / "best_uplift_model.txt") as f:
        best_model_name = f.read().strip()
    with open(DATA_RAW_DIR / "run_config.json") as f:
        schema = json.load(f)
    dataset_name = "Unknown dataset"
    name_path = DATA_RAW_DIR / "dataset_name.txt"
    if name_path.exists():
        dataset_name = name_path.read_text().strip()

    best_col = {"T-Learner": "ite_t_learner", "X-Learner": "ite_x_learner",
                "Causal Forest": "ite_causal_forest"}[best_model_name]
    return dict(scored=scored, policy_sweep=policy_sweep, policy_summary=policy_summary,
                uplift_cmp=uplift_cmp, baseline_cmp=baseline_cmp, explanations=explanations,
                portfolio_text=portfolio_text, run_log=run_log, best_model_name=best_model_name,
                best_col=best_col, schema=schema, dataset_name=dataset_name)


def data_available():
    return (DATA_DIR / "scored_customers.csv").exists() and (DATA_RAW_DIR / "run_config.json").exists()


def cache_key():
    """Changes whenever the live outputs are regenerated, forcing a reload."""
    p = DATA_DIR / "pipeline_run_log.json"
    return p.stat().st_mtime if p.exists() else 0


def list_runs():
    reg = RUNS_DIR / "registry.json"
    if not reg.exists():
        return []
    with open(reg) as f:
        return json.load(f)


def llm_mode_picker(key_prefix):
    """Reusable 3-way explanation-engine picker: template (default, free,
    offline), local LLM via Ollama (free, offline, needs Ollama running),
    or cloud LLM via Claude API (needs the user's own API key, billed to
    their own Anthropic account -- never sent anywhere by this app except
    directly to api.anthropic.com for that one call)."""
    st.markdown("**Explanation engine**")
    mode_label = st.selectbox(
        "How should customer-level explanations be generated?",
        ["Template narrator (default — free, offline, deterministic)",
         "Local LLM via Ollama (free, offline — requires Ollama running on this machine)",
         "Cloud LLM via Claude API (requires your own Anthropic API key)"],
        key=f"{key_prefix}_llm_mode",
    )
    ollama_model = "llama3.2"
    claude_key = None
    if mode_label.startswith("Local LLM"):
        ollama_model = st.text_input("Ollama model name", value="llama3.2", key=f"{key_prefix}_ollama_model",
                                      help="Must already be pulled: `ollama pull llama3.2`")
        st.caption("If Ollama isn't reachable at run time, this automatically falls back to the template narrator — it never breaks the pipeline.")
    elif mode_label.startswith("Cloud LLM"):
        claude_key = st.text_input("Anthropic API key", type="password", key=f"{key_prefix}_claude_key",
                                    help="Used only for this run's subprocess environment — never logged, saved, or sent anywhere except api.anthropic.com.")
        st.caption("Billed to your own Anthropic account. If the key is missing/invalid, this automatically falls back to the template narrator.")

    llm_mode = {"Template": "template", "Local": "ollama", "Cloud": "claude"}[mode_label.split()[0]]
    return llm_mode, ollama_model, claude_key




# Sidebar

st.sidebar.title("📈 ImpactAI")
st.sidebar.caption("Causal Uplift Modeling & Decision Support")

if AUTH_CONFIGURED and CURRENT_USER_EMAIL:
    st.sidebar.success(f"👤 {CURRENT_USER_EMAIL}")
    if st.sidebar.button("Sign out"):
        st.logout()
elif not AUTH_CONFIGURED:
    st.sidebar.caption("🔓 Running unauthenticated (Google Sign-In not configured — see AUTH_SETUP.md)")
st.sidebar.divider()

PAGES = ["Overview", "Model Comparison", "Customer Explorer", "Policy Simulator",
         "LLM Explanations", "Pipeline Health", "Upload Dataset", "Job Queue",
         "Run History (Memory)"]
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.divider()

if data_available():
    D = load_data(cache_key())
    st.sidebar.success(f"**Live dataset:**\n\n{D['dataset_name']}")
    st.sidebar.caption(f"{len(D['scored']):,} customers scored (test set)")

    st.sidebar.divider()
    st.sidebar.subheader("🔀 View using model")
    st.sidebar.caption(
        f"Pipeline's chosen model: **{D['best_model_name']}**. All 3 uplift models "
        f"were trained regardless — switch here to explore any of them live "
        f"(instant, no rerun needed)."
    )
    model_options = {
        f"Pipeline default ({D['best_model_name']})": (D["best_col"], D["best_model_name"]),
        "T-Learner": ("ite_t_learner", "T-Learner"),
        "X-Learner": ("ite_x_learner", "X-Learner"),
        "Causal Forest": ("ite_causal_forest", "Causal Forest"),
    }
    chosen_label = st.sidebar.selectbox("Uplift model", list(model_options.keys()), label_visibility="collapsed")
    VIEW_COL, VIEW_MODEL_NAME = model_options[chosen_label]
    if VIEW_MODEL_NAME != D["best_model_name"]:
        st.sidebar.caption(
            "⚠️ Overview/Explorer/Simulator below now reflect **" + VIEW_MODEL_NAME + "**, not the "
            "pipeline's official pick. The LLM Explanations and the staged/released policy "
            "recommendation still reflect the pipeline's official model."
        )
else:
    D = None
    VIEW_COL, VIEW_MODEL_NAME = None, None
    st.sidebar.warning("No pipeline results yet. Use **Upload Dataset** to run one, "
                        "or run `python3 src/00_orchestrator.py` for the default Hillstrom dataset.")

st.sidebar.divider()
n_remembered = len(list_runs())
st.sidebar.caption(f"🧠 Memory: {n_remembered} past run(s) remembered — see **Run History**.")



# Overview

if page == "Overview":
    st.title("ImpactAI: Causal Uplift Decision Support")
    st.markdown("Who should we target to maximize the **incremental** impact of a campaign — not just who's likely to respond anyway.")

    if D is None:
        st.info("Upload a dataset (or run the default pipeline) to see results here.")
    else:
        scored, schema = D["scored"], D["schema"]
        treatment_col, outcome_col = schema["treatment_col"], schema["outcome_col"]
        best_col, best_name = VIEW_COL, VIEW_MODEL_NAME

        best_auuc = D["uplift_cmp"].loc[best_name, "AUUC"]
        random_auuc = D["uplift_cmp"].loc["Random targeting (baseline)", "AUUC"]
        optimal_row = D["policy_summary"][D["policy_summary"]["policy"].str.startswith("D)")].iloc[0]
        blanket_row = D["policy_summary"][D["policy_summary"]["policy"].str.startswith("A)")].iloc[0]
        roi_lift = optimal_row["roi_pct"] - blanket_row["roi_pct"]
        email_saved_pct = (1 - optimal_row["n_targeted"] / blanket_row["n_targeted"]) * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers scored", f"{len(scored):,}")
        c2.metric("Best uplift model", best_name, f"AUUC {best_auuc:.0f} vs {random_auuc:.0f} random")
        c3.metric("Optimal-policy ROI", f"{optimal_row['roi_pct']:.1f}%", f"{roi_lift:+.1f}pp vs blanket targeting")
        c4.metric("Contacts saved", f"{email_saved_pct:.0f}%", "vs targeting everyone")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Predicted uplift distribution")
            fig = px.histogram(scored, x=best_col, nbins=60,
                                labels={best_col: f"Predicted treatment effect on P({outcome_col}) ({best_name})"})
            fig.add_vline(x=0, line_dash="dash", line_color="black")
            st.plotly_chart(fig, width='stretch')
        with col2:
            st.subheader(f"'{outcome_col}' rate: treated vs control")
            rates = scored.groupby(treatment_col)[outcome_col].mean().reset_index()
            rates[treatment_col] = rates[treatment_col].map({0: "Control", 1: "Treated"})
            fig2 = px.bar(rates, x=treatment_col, y=outcome_col, color=treatment_col,
                          labels={outcome_col: f"{outcome_col} rate"})
            st.plotly_chart(fig2, width='stretch')

        st.subheader("Portfolio-level recommendation")
        st.info(D["portfolio_text"])



# Model Comparison

elif page == "Model Comparison":
    st.title("Model Comparison")
    if D is None:
        st.info("No results yet -- upload a dataset or run the default pipeline first.")
    else:
        scored, schema = D["scored"], D["schema"]
        treatment_col, outcome_col = schema["treatment_col"], schema["outcome_col"]
        actual_best_by_auuc = D["uplift_cmp"].drop(index="Random targeting (baseline)")["AUUC"].astype(float).idxmax()

        st.subheader(f"Baseline predictive models (correlational: 'who will {outcome_col}?')")
        st.dataframe(D["baseline_cmp"], width='stretch')

        st.subheader(f"Causal uplift models (causal: 'who will {outcome_col} BECAUSE of the treatment?')")
        st.dataframe(D["uplift_cmp"], width='stretch')
        caption_text = (
            "Evaluated by AUUC (Area Under the Uplift Curve) on a held-out test set — the standard "
            "metric for real data, where no individual's true counterfactual outcome is ever "
            f"observable. All three causal models are compared to random targeting; "
            f"**{actual_best_by_auuc}** actually has the highest AUUC."
        )
        if VIEW_MODEL_NAME != actual_best_by_auuc:
            caption_text += f" You're currently viewing **{VIEW_MODEL_NAME}** (switch back in the sidebar to see the best-by-AUUC model)."
        st.caption(caption_text)

        st.subheader("Qini-style targeting curve")
        fracs = np.linspace(0.05, 1.0, 20)
        def qini(model_col):
            order = scored[model_col].sort_values(ascending=False).index
            y, t = scored.loc[order, outcome_col].values, scored.loc[order, treatment_col].values
            n = len(y)
            vals = []
            for frac in fracs:
                k = int(n * frac)
                yk, tk = y[:k], t[:k]
                n1, n0 = tk.sum(), (1 - tk).sum()
                if n1 == 0 or n0 == 0:
                    vals.append(0.0); continue
                uplift = yk[tk == 1].sum() / n1 - yk[tk == 0].sum() / n0
                vals.append(uplift * n1)
            return vals

        fig = go.Figure()
        for label, col in [("T-Learner", "ite_t_learner"), ("X-Learner", "ite_x_learner"), ("Causal Forest", "ite_causal_forest")]:
            fig.add_trace(go.Scatter(x=fracs * 100, y=qini(col), name=label, mode="lines+markers"))
        fig.update_layout(xaxis_title="% of customers targeted", yaxis_title=f"Cumulative incremental {outcome_col}")
        st.plotly_chart(fig, width='stretch')



# Customer Explorer

elif page == "Customer Explorer":
    st.title("Customer Explorer")
    st.caption("Filter and inspect individual-level uplift scores.")

    if D is None:
        st.info("No results yet -- upload a dataset or run the default pipeline first.")
    else:
        scored, schema = D["scored"], D["schema"]
        best_col = VIEW_COL
        id_col = schema.get("id_col")
        num_feats = schema["numeric_features"]
        cat_feats = schema["categorical_features"]

        filt_col1, filt_col2, filt_col3 = st.columns(3)
        with filt_col1:
            lo, hi = float(scored[best_col].min() * 100), float(scored[best_col].max() * 100)
            step = (hi - lo) / 100 or 0.1
            min_uplift = st.slider("Minimum predicted uplift (pp)", lo, hi, lo, step) / 100
        with filt_col2:
            cat_filter_col = cat_feats[0] if cat_feats else None
            if cat_filter_col:
                options = scored[cat_filter_col].astype(str).unique().tolist()
                cat_selection = st.multiselect(cat_filter_col, options, default=options)
            else:
                cat_selection = None
                st.caption("(no categorical feature to filter by)")
        with filt_col3:
            num_filter_col = num_feats[0] if num_feats else None
            if num_filter_col:
                nlo, nhi = float(scored[num_filter_col].min()), float(scored[num_filter_col].max())
                num_range = st.slider(num_filter_col, nlo, nhi, (nlo, nhi))
            else:
                num_range = None
                st.caption("(no numeric feature to filter by)")

        filtered = scored[scored[best_col] >= min_uplift]
        if cat_filter_col and cat_selection is not None:
            filtered = filtered[filtered[cat_filter_col].astype(str).isin(cat_selection)]
        if num_filter_col and num_range is not None:
            filtered = filtered[filtered[num_filter_col].between(*num_range)]

        st.metric("Customers matching filter", f"{len(filtered):,}")
        show_cols = ([id_col] if id_col and id_col in filtered.columns else []) + \
                    num_feats + cat_feats + ["ite_t_learner", "ite_x_learner", "ite_causal_forest"]
        show_cols = [c for c in show_cols if c in filtered.columns]
        st.dataframe(
            filtered[show_cols].sort_values(best_col, ascending=False).head(500),
            width='stretch', height=450
        )
        st.download_button("Download filtered results as CSV",
                            filtered[show_cols].to_csv(index=False), "filtered_customers.csv")



# Policy Simulator

elif page == "Policy Simulator":
    st.title("Policy Simulator")

    if D is None:
        st.info("No results yet -- upload a dataset or run the default pipeline first.")
    else:
        scored, schema = D["scored"], D["schema"]
        best_col, best_name = VIEW_COL, VIEW_MODEL_NAME
        outcome_col = schema["outcome_col"]
        revenue_col = schema.get("revenue_col")

        st.caption(f"Adjust business assumptions to see how the ROI-optimal targeting cutoff changes in real time. "
                   f"Uses {best_name} (best AUUC) predicted uplift scores.")

        c1, c2 = st.columns(2)
        with c1:
            cost_per_contact = st.slider("Cost per contact ($)", 0.01, 5.00, float(schema.get("cost_per_treatment", 0.10)), 0.01)
        with c2:
            if revenue_col and revenue_col in scored.columns:
                positive = scored[scored[outcome_col] == 1]
                default_rev = positive[revenue_col].mean() if len(positive) and positive[revenue_col].mean() > 0 else 5.0
            else:
                default_rev = 5.0
            revenue_per_outcome = st.slider(f"Revenue per incremental '{outcome_col}' ($)", 0.5, 50.0, float(round(default_rev, 2)), 0.5)

        ite = scored[best_col].values
        order = np.argsort(-ite)
        ite_sorted = ite[order]
        n = len(ite)
        fractions = np.linspace(0.01, 1.0, 100)
        rows = []
        for frac in fractions:
            k = max(1, int(n * frac))
            targeted = ite_sorted[:k]
            cost = k * cost_per_contact
            revenue = targeted.sum() * revenue_per_outcome
            profit = revenue - cost
            rows.append({"pct_targeted": frac * 100, "profit": profit, "roi_pct": (profit / cost * 100) if cost > 0 else np.nan})
        sim = pd.DataFrame(rows)
        best = sim.loc[sim["profit"].idxmax()]

        r1, r2, r3 = st.columns(3)
        r1.metric("Optimal targeting %", f"{best['pct_targeted']:.0f}%")
        r2.metric("Max simulated profit", f"${best['profit']:,.0f}")
        r3.metric("ROI at optimum", f"{best['roi_pct']:.1f}%")

        fig = px.line(sim, x="pct_targeted", y="profit", labels={"pct_targeted": "% targeted", "profit": "Profit ($)"})
        fig.add_vline(x=best["pct_targeted"], line_dash="dash", line_color="red")
        fig.add_hline(y=0, line_color="black", line_width=1)
        st.plotly_chart(fig, width='stretch')



# LLM Explanations

elif page == "LLM Explanations":
    st.title("Grounded LLM Explanations")
    st.caption("The language layer only rephrases pre-verified evidence (predicted uplift, model agreement, rule-based drivers) — it cannot invent numbers.")

    if D is None:
        st.info("No results yet -- upload a dataset or run the default pipeline first.")
    else:
        for _, row in D["explanations"].iterrows():
            color = {"TARGET": "🟢", "DO NOT TARGET": "🔴", "LOW PRIORITY / OPTIONAL": "🟡"}.get(row["recommended_action"], "⚪")
            with st.expander(f"{color} Customer {row['customer_id']} — {row['recommended_action']} ({row['predicted_uplift_pp']:+.2f}pp, confidence: {row['confidence']})"):
                st.write(row["explanation"])
                st.caption(f"Generated by: {row['generation_source']}")



# Pipeline Health

elif page == "Pipeline Health":
    st.title("Pipeline Health & Observability")

    if D is None:
        st.info("No results yet -- upload a dataset or run the default pipeline first.")
    else:
        run_log = D["run_log"]
        st.metric("Overall run status", run_log.get("run_status", "unknown"))

        stage_rows = [{"stage": s["stage"], "status": s["status"], "duration_sec": s["duration_sec"]} for s in run_log["stages"]]
        st.dataframe(pd.DataFrame(stage_rows), width='stretch')

        fig = px.bar(pd.DataFrame(stage_rows), x="stage", y="duration_sec", color="status")
        st.plotly_chart(fig, width='stretch')

        st.subheader("Approval gate status")
        released_path = DATA_DIR / "campaign_recommendation_RELEASED.json"
        if released_path.exists():
            with open(released_path) as f:
                released = json.load(f)
            st.success(f"Recommendations RELEASED by {released.get('approved_by')} at {released.get('approved_at')}")
            st.json(released)
        else:
            st.warning("Recommendations are still PENDING approval (staged, not released).")



# Upload Dataset -- the "any CSV" entry point

elif page == "Upload Dataset":
    st.title("Upload a Dataset & Run the Pipeline")
    st.caption(
        "Works on any campaign dataset with a treatment/control assignment and a binary "
        "outcome — not just Hillstrom. Column roles are auto-detected; you can override "
        "any of them below before running."
    )

    uploaded = st.file_uploader("Upload a campaign CSV", type=["csv"])

    MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB hard limit
    if uploaded is not None and uploaded.size > MAX_UPLOAD_BYTES:
        st.error(
            f"File is {uploaded.size / (1024*1024):.1f} MB, which exceeds the "
            f"100 MB limit. Downsample your CSV (e.g. `df.sample(n=100000)`) "
            f"before uploading, or run it via the CLI orchestrator directly, "
            f"which has no upload-transport size limit (only your machine's "
            f"disk/memory)."
        )
        uploaded = None

    with st.expander("Or: rerun the built-in Hillstrom dataset with different model choices"):
        st.caption("No upload needed — just pick which models to use and rerun.")
        dc1, dc2 = st.columns(2)
        with dc1:
            default_baseline_model = st.selectbox(
                "Baseline (predictive) model", 
                ["auto (highest AUC)", "Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"],
                key="default_baseline"
            )
        with dc2:
            default_uplift_model = st.selectbox(
                "Uplift (causal) model",
                ["auto (highest AUUC)", "T-Learner", "X-Learner", "Causal Forest"],
                key="default_uplift"
            )
        default_llm_mode, default_ollama_model, default_claude_key = llm_mode_picker("default")
        rc1, rc2 = st.columns(2)
        with rc1:
            run_now = st.button("🚀 Rerun Hillstrom now (blocks until done)")
        with rc2:
            run_queued = st.button("🕒 Queue for background processing (async)")

        if run_now:
            cmd = [sys.executable, str(SRC_DIR / "00_orchestrator.py"),
                   "--baseline_model", "auto" if default_baseline_model.startswith("auto") else default_baseline_model,
                   "--uplift_model", "auto" if default_uplift_model.startswith("auto") else default_uplift_model,
                   "--llm_mode", default_llm_mode]
            if CURRENT_USER_EMAIL:
                cmd += ["--submitted_by", CURRENT_USER_EMAIL]
            run_env = os.environ.copy()
            if default_llm_mode == "claude" and default_claude_key:
                # Scoped to THIS subprocess's environment only -- never
                # written to disk, never affects any other request/session.
                run_env["ANTHROPIC_API_KEY"] = default_claude_key
            if default_llm_mode == "ollama" and default_ollama_model:
                run_env["OLLAMA_MODEL"] = default_ollama_model
            with st.spinner("Running full pipeline on the Hillstrom dataset... 1-3 minutes."):
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=run_env)
            failure_markers = ("FAILED", "HALTED_ON_FAILURE", "HALTED_ON_TIMEOUT", "Traceback")
            looks_failed = result.returncode != 0 or any(m in result.stdout for m in failure_markers)
            if not looks_failed:
                st.success("Done! Results updated — check Overview or Run History.")
                st.cache_data.clear()
            else:
                st.error(f"Pipeline failed (exit code {result.returncode}).")
                with st.expander("Show full log", expanded=True):
                    st.code("=== STDOUT ===\n" + result.stdout[-4000:] +
                            "\n\n=== STDERR ===\n" + (result.stderr[-4000:] or "(empty)"))

        if run_queued:
            if default_llm_mode == "claude":
                st.warning("Queued/background jobs don't support a per-job API key — set "
                           "ANTHROPIC_API_KEY as an environment variable before starting "
                           "`worker.py` if you want Claude explanations on queued runs. "
                           "This job will use the template narrator unless that's already set.")
            sys.path.insert(0, str(SRC_DIR))
            from worker import submit_job, queue_length
            jid = submit_job(
                baseline_model="auto" if default_baseline_model.startswith("auto") else default_baseline_model,
                uplift_model="auto" if default_uplift_model.startswith("auto") else default_uplift_model,
                llm_mode=default_llm_mode,
                submitted_by=CURRENT_USER_EMAIL,
            )
            st.success(f"Queued as `{jid}` (position {queue_length()} in queue). "
                       f"Check the **Job Queue** page for status. "
                       f"⚠️ Requires `python3 src/worker.py` running as a separate process to actually process the queue.")

    if uploaded is not None:
        preview_df = pd.read_csv(uploaded)
        st.write(f"**{preview_df.shape[0]:,} rows x {preview_df.shape[1]} columns**")
        st.dataframe(preview_df.head(10), width='stretch')

        from schema_config import infer_schema
        with st.spinner("Inferring column roles..."):
            inferred = infer_schema(preview_df)

        st.subheader("Confirm or override column roles")
        all_cols = ["(auto-detect)"] + list(preview_df.columns)

        c1, c2 = st.columns(2)
        with c1:
            treatment_default = inferred["treatment_col"] or inferred["treatment_binarize_source"]
            treatment_col = st.selectbox(
                "Treatment / campaign column", all_cols,
                index=(all_cols.index(treatment_default) if treatment_default in all_cols else 0)
            )
            outcome_col = st.selectbox(
                "Outcome column (binary)", all_cols,
                index=(all_cols.index(inferred["outcome_col"]) if inferred["outcome_col"] in all_cols else 0)
            )
        with c2:
            revenue_col = st.selectbox(
                "Revenue column (optional)", all_cols,
                index=(all_cols.index(inferred["revenue_col"]) if inferred["revenue_col"] in all_cols else 0)
            )
            id_col = st.selectbox(
                "ID column (optional)", all_cols,
                index=(all_cols.index(inferred["id_col"]) if inferred["id_col"] in all_cols else 0)
            )

        cost_per_contact = st.number_input("Cost per contact ($, used in ROI simulation)", 0.01, 100.0, 0.10, 0.01)
        dataset_name = st.text_input("Dataset name (for the run history)", value=uploaded.name)
        upload_llm_mode, upload_ollama_model, upload_claude_key = llm_mode_picker("upload")

        st.subheader("Choose which models to run")
        st.caption("All candidate models are always trained and compared for transparency — "
                   "these choices only decide which one becomes 'the' model used for the "
                   "policy recommendation, explanations, and dashboard default view.")
        mc1, mc2 = st.columns(2)
        with mc1:
            baseline_model = st.selectbox(
                "Baseline (predictive) model",
                ["auto (highest AUC)", "Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"],
            )
        with mc2:
            uplift_model = st.selectbox(
                "Uplift (causal) model",
                ["auto (highest AUUC)", "T-Learner", "X-Learner", "Causal Forest"],
            )

        uc1, uc2 = st.columns(2)
        with uc1:
            run_now_custom = st.button("🚀 Run now (blocks until done)", type="primary")
        with uc2:
            run_queued_custom = st.button("🕒 Queue for background processing (async)")

        if run_now_custom or run_queued_custom:
            # Sanitize the filename before it ever touches the filesystem:
            # strip any directory components (blocks '../../' traversal) and
            # restrict to a safe character set. A crafted upload filename is
            # untrusted input, exactly like the file content.
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uploaded.name).name)
            stem, ext = (safe_name.rsplit(".", 1) + ["csv"])[:2]
            safe_name = f"{stem[:150]}.{ext.lower()}"
            if not safe_name.lower().endswith(".csv"):
                safe_name += ".csv"
            save_path = UPLOADS_DIR / safe_name
            preview_df.to_csv(save_path, index=False)

            cmd_args = {
                "input_csv": str(save_path), "dataset_name": dataset_name,
                "cost_per_treatment": cost_per_contact,
                "baseline_model": "auto" if baseline_model.startswith("auto") else baseline_model,
                "uplift_model": "auto" if uplift_model.startswith("auto") else uplift_model,
                "llm_mode": upload_llm_mode,
                "submitted_by": CURRENT_USER_EMAIL,
            }
            if treatment_col != "(auto-detect)":
                cmd_args["treatment_col"] = treatment_col
            if outcome_col != "(auto-detect)":
                cmd_args["outcome_col"] = outcome_col
            if revenue_col != "(auto-detect)":
                cmd_args["revenue_col"] = revenue_col
            if id_col != "(auto-detect)":
                cmd_args["id_col"] = id_col

            if run_queued_custom:
                if upload_llm_mode == "claude":
                    st.warning("Queued/background jobs don't support a per-job API key — set "
                               "ANTHROPIC_API_KEY as an environment variable before starting "
                               "`worker.py` if you want Claude explanations on this queued run. "
                               "It will use the template narrator otherwise.")
                sys.path.insert(0, str(SRC_DIR))
                from worker import submit_job, queue_length
                jid = submit_job(**cmd_args)
                st.success(f"Queued as `{jid}` (position {queue_length()} in queue). "
                           f"Check the **Job Queue** page for status. "
                           f"⚠️ Requires `python3 src/worker.py` running as a separate process to actually process the queue.")
                st.stop()

            cmd = [sys.executable, str(SRC_DIR / "00_orchestrator.py"),
                   "--input", cmd_args["input_csv"],
                   "--dataset_name", cmd_args["dataset_name"],
                   "--cost_per_treatment", str(cmd_args["cost_per_treatment"]),
                   "--baseline_model", cmd_args["baseline_model"],
                   "--uplift_model", cmd_args["uplift_model"],
                   "--llm_mode", cmd_args["llm_mode"]]
            if CURRENT_USER_EMAIL:
                cmd += ["--submitted_by", CURRENT_USER_EMAIL]
            if "treatment_col" in cmd_args:
                cmd += ["--treatment_col", cmd_args["treatment_col"]]
            if "outcome_col" in cmd_args:
                cmd += ["--outcome_col", cmd_args["outcome_col"]]
            if "revenue_col" in cmd_args:
                cmd += ["--revenue_col", cmd_args["revenue_col"]]
            if "id_col" in cmd_args:
                cmd += ["--id_col", cmd_args["id_col"]]

            run_env = os.environ.copy()
            if upload_llm_mode == "claude" and upload_claude_key:
                run_env["ANTHROPIC_API_KEY"] = upload_claude_key
            if upload_llm_mode == "ollama" and upload_ollama_model:
                run_env["OLLAMA_MODEL"] = upload_ollama_model

            with st.spinner("Running full pipeline: preprocessing -> baseline models -> "
                             "uplift modeling -> policy simulation -> explanations. "
                             "This can take 1-3 minutes..."):
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=run_env)

            # Defensive double-check: even if returncode looks like success,
            # scan stdout for the orchestrator's own failure markers. This
            # guards against any environment where a subprocess wrapper
            # doesn't propagate exit codes correctly -- a silently "successful"
            # failure is worse than a loud one.
            failure_markers = ("FAILED", "HALTED_ON_FAILURE", "HALTED_ON_TIMEOUT", "Traceback")
            looks_failed = result.returncode != 0 or any(m in result.stdout for m in failure_markers)

            if not looks_failed:
                st.success("Pipeline complete! Results saved and remembered. "
                           "Go to **Overview** to see them, or **Run History** to compare with past runs.")
                st.cache_data.clear()
                with st.expander("Show pipeline log"):
                    st.code(result.stdout[-4000:])
            else:
                st.error(f"Pipeline failed (exit code {result.returncode}) -- full log below, "
                         f"including stderr, which usually has the real cause.")
                with st.expander("Show full pipeline log (stdout + stderr)", expanded=True):
                    st.code("=== STDOUT ===\n" + result.stdout[-4000:] +
                            "\n\n=== STDERR ===\n" + (result.stderr[-4000:] or "(empty)"))



# Run History (Memory)

elif page == "Job Queue":
    st.title("🕒 Job Queue")
    st.caption(
        "Jobs submitted via 'Queue for background processing' on the Upload Dataset page "
        "land here. **This requires a separate worker process to actually run them:**"
    )
    st.code("python3 src/worker.py", language="bash")
    st.caption(
        "Without that process running, jobs will sit in QUEUED status indefinitely — "
        "submitting a job always succeeds instantly (that's the point: the web app "
        "never blocks or rejects under load), but processing still happens on whatever "
        "machine(s) run worker.py, one job at a time per worker process."
    )

    sys.path.insert(0, str(SRC_DIR))
    from worker import queue_length, STATUS_DIR

    qc1, qc2 = st.columns(2)
    qc1.metric("Jobs currently queued (not yet started)", queue_length())
    status_files = sorted(STATUS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    qc2.metric("Total jobs tracked (all statuses)", len(status_files))

    if st.button("🔄 Refresh"):
        st.rerun()

    if not status_files:
        st.info("No jobs submitted yet.")
    else:
        rows = []
        for f in status_files[:50]:
            with open(f) as fh:
                s = json.load(fh)
            rows.append({
                "job_id": s.get("job_id"), "status": s.get("status"),
                "updated_at": s.get("updated_at"), "error": s.get("error", ""),
            })
        st.dataframe(pd.DataFrame(rows), width='stretch')

elif page == "Run History (Memory)":
    st.title("🧠 Run History (Memory)")
    st.caption(
        "Every full pipeline run is preserved, not overwritten. This page reads "
        "runs/registry.json, which the orchestrator appends to after every successful run."
    )

    runs = list_runs()
    if not runs:
        st.info("No runs remembered yet. Run the pipeline at least once (default or via Upload Dataset).")
    else:
        hist_df = pd.DataFrame(runs)

        if AUTH_CONFIGURED and CURRENT_USER_EMAIL:
            scope = st.radio("Show", ["My runs", "All runs"], horizontal=True)
            if scope == "My runs" and "submitted_by" in hist_df.columns:
                hist_df = hist_df[hist_df["submitted_by"] == CURRENT_USER_EMAIL]
                if hist_df.empty:
                    st.info("You haven't submitted any runs yet — showing nothing until you run the pipeline.")

        display_cols = [c for c in [
            "run_id", "dataset_name", "submitted_by", "completed_at", "n_rows",
            "baseline_model_choice", "best_baseline_model", "best_baseline_auc",
            "uplift_model_choice", "best_uplift_model", "best_uplift_auuc",
            "random_baseline_auuc", "blanket_roi_pct", "optimal_roi_pct", "roi_lift_pp", "llm_mode"
        ] if c in hist_df.columns]
        st.dataframe(hist_df[display_cols].sort_values("completed_at", ascending=False), width='stretch')
        st.caption(
            "`*_model_choice` shows what the user requested ('auto' = let the pipeline pick the best); "
            "`best_*_model` shows what was actually used for that run. `submitted_by` reflects the "
            "signed-in Google account at run time, or 'anonymous' when auth isn't configured."
        )

        if hist_df.empty:
            st.stop()

        st.subheader("Compare ROI lift across every remembered run")
        if "roi_lift_pp" in hist_df.columns:
            fig = px.bar(hist_df, x="dataset_name", y="roi_lift_pp",
                         labels={"roi_lift_pp": "ROI lift vs. blanket targeting (pp)", "dataset_name": "Dataset"},
                         color="roi_lift_pp", color_continuous_scale="RdYlGn")
            st.plotly_chart(fig, width='stretch')

        st.subheader("Inspect a past run's figures")
        run_ids = hist_df["run_id"].tolist()
        chosen = st.selectbox("Select a run", run_ids[::-1])
        run_fig_dir = RUNS_DIR / chosen / "figures"
        if run_fig_dir.exists():
            fig_files = sorted(run_fig_dir.glob("*.png"))
            cols = st.columns(2)
            for i, f in enumerate(fig_files):
                with cols[i % 2]:
                    st.image(str(f), caption=f.name, width='stretch')
        else:
            st.warning("No figures found for this run.")
