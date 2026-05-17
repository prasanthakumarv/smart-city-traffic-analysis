#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# push_to_github.sh
# One-shot script to create a GitHub repo and push the Smart City project.
#
# Usage:
#   chmod +x push_to_github.sh
#   ./push_to_github.sh <github_username> <personal_access_token>
#
# Example:
#   ./push_to_github.sh johndoe ghp_xxxxxxxxxxxxxxxxxxxx
# ─────────────────────────────────────────────────────────────────────────────

set -e  # Exit immediately on any error

# ── Args ──────────────────────────────────────────────────────────────────────
GITHUB_USER="${1}"
GITHUB_TOKEN="${2}"
REPO_NAME="smart-city-traffic-analysis"
REPO_DESC="Smart City Traffic Intelligence & Air Quality Monitoring System — Python, Streamlit, Scikit-learn, Plotly"

if [[ -z "$GITHUB_USER" || -z "$GITHUB_TOKEN" ]]; then
  echo "Usage: ./push_to_github.sh <github_username> <personal_access_token>"
  exit 1
fi

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  Smart City Project → GitHub Push"
echo "  User : $GITHUB_USER"
echo "  Repo : $REPO_NAME"
echo "═══════════════════════════════════════════════════════════"
echo ""

# ── Step 1: Create the GitHub repository via API ──────────────────────────────
echo "► Creating GitHub repository..."
HTTP_STATUS=$(curl -s -o /tmp/gh_create_response.json -w "%{http_code}" \
  -X POST \
  -H "Authorization: token ${GITHUB_TOKEN}" \
  -H "Accept: application/vnd.github.v3+json" \
  https://api.github.com/user/repos \
  -d "{
    \"name\": \"${REPO_NAME}\",
    \"description\": \"${REPO_DESC}\",
    \"private\": false,
    \"auto_init\": false,
    \"has_issues\": true,
    \"has_projects\": true,
    \"has_wiki\": true
  }")

if [[ "$HTTP_STATUS" == "201" ]]; then
  echo "  ✓ Repository created: https://github.com/${GITHUB_USER}/${REPO_NAME}"
elif [[ "$HTTP_STATUS" == "422" ]]; then
  echo "  ⚠ Repository already exists — continuing with push..."
else
  echo "  ✗ Failed to create repo (HTTP $HTTP_STATUS)"
  cat /tmp/gh_create_response.json
  exit 1
fi

# ── Step 2: Initialise git if needed ─────────────────────────────────────────
echo ""
echo "► Setting up git..."

if [ ! -d ".git" ]; then
  git init
  echo "  ✓ Git initialised"
else
  echo "  ✓ Git already initialised"
fi

# ── Step 3: Configure git identity ───────────────────────────────────────────
git config user.email "${GITHUB_USER}@users.noreply.github.com"
git config user.name  "${GITHUB_USER}"

# ── Step 4: Create .gitignore additions for large model files ────────────────
cat >> .gitignore << 'GITIGNORE'
# Large generated files (re-run main.py to regenerate)
data/raw/*.csv
data/cleaned/*.csv
data/processed/*.csv
models/traffic_model.pkl
models/scaler.pkl
logs/
GITIGNORE

# ── Step 5: Stage all files ───────────────────────────────────────────────────
echo ""
echo "► Staging files..."
git add .
git status --short | head -40
echo ""

# ── Step 6: Commit ────────────────────────────────────────────────────────────
echo "► Creating initial commit..."
git commit -m "feat: initial release — Smart City Traffic & AQI Intelligence System

- Full data cleaning pipeline (15K AQI + 12K traffic records)
- Feature engineering with lag, rolling stats, cyclic encoding
- RandomForest + GradientBoosting traffic density prediction (R² 0.75)
- 6-page Streamlit dashboard with Plotly/Mapbox visualisations
- AI-powered smart city recommendations
- 3 Jupyter notebooks (cleaning, EDA, model training)
- Docker, Streamlit Cloud, and Render deployment ready
- Power BI compatible CSV outputs
- Complete README with installation and deployment guide"

# ── Step 7: Set remote ───────────────────────────────────────────────────────
echo ""
echo "► Configuring remote..."
REMOTE_URL="https://${GITHUB_USER}:${GITHUB_TOKEN}@github.com/${GITHUB_USER}/${REPO_NAME}.git"

git remote remove origin 2>/dev/null || true
git remote add origin "${REMOTE_URL}"

# ── Step 8: Push ─────────────────────────────────────────────────────────────
echo "► Pushing to GitHub (this may take a moment)..."
git branch -M main
git push -u origin main --force

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  ✅  SUCCESS!"
echo ""
echo "  Repository : https://github.com/${GITHUB_USER}/${REPO_NAME}"
echo "  Clone URL  : https://github.com/${GITHUB_USER}/${REPO_NAME}.git"
echo ""
echo "  Next steps:"
echo "    1. Deploy dashboard → https://share.streamlit.io"
echo "       Main file: dashboard/streamlit_app.py"
echo ""
echo "    2. Add repo topics on GitHub:"
echo "       python  streamlit  machine-learning  data-science"
echo "       air-quality  traffic-analysis  smart-city  plotly"
echo ""
echo "    3. Star your own repo to boost visibility ⭐"
echo "═══════════════════════════════════════════════════════════"
