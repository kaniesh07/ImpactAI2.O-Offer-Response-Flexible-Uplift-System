# Google Sign-In Setup

ImpactAI uses Streamlit's native OIDC authentication (`st.login()` / `st.user`,
available in Streamlit 1.42+) to support Google Sign-In. This CANNOT be
pre-configured for you — OAuth requires credentials tied to your own Google
Cloud project. This is inherent to how OAuth works, not a shortcut anyone
can bypass. The steps below take about 10 minutes.

## Why sign in at all?

Without auth, every run is recorded as `submitted_by: "anonymous"` and the
Run History page shows everyone's runs mixed together. With Google Sign-In
enabled, every run is tagged with the signed-in user's email, and the Run
History page gets a "My runs / All runs" toggle.

**If you don't need per-user history, skip this entirely** — the app runs
in unauthenticated mode by default, with zero configuration, and every
other feature works identically either way.

## Step 1 — Create a Google OAuth client

1. Go to [Google Cloud Console](https://console.cloud.google.com/) and
   select or create a project.
2. Navigate to **APIs & Services -> Credentials**.
3. Click **Create Credentials -> OAuth client ID**.
4. If prompted, configure the **OAuth consent screen** first:
   - User type: "External" (unless this is for an internal Google
     Workspace org, then "Internal")
   - App name, support email, developer contact — fill in your own
   - Scopes: the defaults (`openid`, `email`, `profile`) are sufficient
5. Back in "Create OAuth client ID":
   - Application type: **Web application**
   - Name: anything (e.g. "ImpactAI")
   - **Authorized redirect URIs**: add the exact URL your deployed app will
     use, with `/oauth2callback` appended. Examples:
     - Local testing: `http://localhost:8501/oauth2callback`
     - Streamlit Cloud: `https://your-app-name.streamlit.app/oauth2callback`
     - Your own domain: `https://yourdomain.com/oauth2callback`
6. Click **Create**. Copy the **Client ID** and **Client Secret** shown —
   you'll need both in Step 2.

## Step 2 — Populate `.streamlit/secrets.toml`

Create (or edit) `.streamlit/secrets.toml` in the project root. **This file
must NEVER be committed to git** — it's already listed in `.gitignore`.

```toml
[auth]
redirect_uri = "http://localhost:8501/oauth2callback"   # match Step 1 exactly
cookie_secret = "generate-a-random-32+-char-string-here"

[auth.google]
client_id = "your-client-id.apps.googleusercontent.com"
client_secret = "your-client-secret"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

Generate a random `cookie_secret` (any long random string works, e.g.):
```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

## Step 3 — Restart the app

```bash
streamlit run app.py
```

You should now see a "Sign in with Google" button before the dashboard
loads. If `secrets.toml` isn't configured correctly, the app automatically
falls back to unauthenticated mode instead of crashing — check your
terminal for any Streamlit startup warnings if sign-in doesn't appear.

## Deploying with auth (Streamlit Community Cloud, etc.)

Most hosting platforms have a "Secrets" section in their dashboard instead
of a local file — paste the same TOML content there. **Never** put real
credentials in environment variables that get logged or in files tracked
by git.

## What per-user memory does and doesn't do

- **Does:** tag every pipeline run with the signed-in user's email; let
  users filter Run History to their own runs.
- **Doesn't:** restrict who can access the app itself once signed in (no
  role-based permissions, no admin/viewer distinction), isolate uploaded
  data between users (all uploads currently land in the same shared
  `data/uploads/` directory), or provide any data-access control beyond
  "logged in or not." For a real multi-tenant deployment where users
  shouldn't see each other's data at all, this needs a proper
  authorization layer on top of what's here — that's a larger project than
  sign-in alone.
