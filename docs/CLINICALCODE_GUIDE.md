# ClinicalCode AI — Phases 5B–12

Vivek Sinha | Portfolio implementation of MSc Data Science dissertation.

## Existing project

Project root: `E:\Partition_Tools\ClinicalCode-AI`. The extension uses the already validated `app/inference.py`, `app/confidence.py`, `app/research_metrics.py` and `app/research_results.py`, but does not overwrite them. It reads the checkpoint at `models/pubmedbert`, class mapping at `configs/label_mapping.csv`, and archived research tables under `artifacts/research`. It reads the patient-disjoint final dataset from `data/processed/patient_disjoint_10000.csv`, or the unique same-named file under `artifacts/research`. Do not move the existing models, archives, or data.

The extension creates a separate FastAPI entry point (`app.cc_api:app`) and Streamlit entry point (`dashboard/clinicalcode_dashboard.py`), so that previous validated code remains intact.

Architecture:

```mermaid
flowchart LR
  U[Synthetic notes] --> S[Streamlit 8502]
  S --> A[FastAPI 8001]
  A --> P[Local PubMedBERT CPU]
  P --> T[Top codes and research threshold]
  T --> S
  A --> E[Read-only archived evidence]
  E --> S
  T --> H[(Metadata-only history)]
```

History uses SQLite for native execution; Docker Compose uses an isolated PostgreSQL database. They are separate stores; the patch does not migrate records between them.

## Before starting

Open VS Code in the ClinicalCode-AI folder. Activate the existing Python 3.12 environment in every new terminal:

```powershell
Set-Location 'E:\Partition_Tools\ClinicalCode-AI'
.\.venv\Scripts\Activate.ps1
python --version
```

The commands below assume the ZIP was installed using the supplied install_patch.ps1. If any command fails, stop at that phase and inspect the first error. Do not delete files, reinstall Python, retrain models, or stop AgentWork-AI.

## 5B — Archived XAI and evidence

```powershell
python -m pip install -r requirements-clinicalcode-app.txt
python -m pip check
python -m scripts.cc_phase_check 5b
```

Expected: `PHASE 5B VALIDATION: PASS`, 10,000 records, 20 classes, 3,295 unique patient IDs, splits 7,965/981/1,054, zero patient overlap, 130 SHAP rows and 36 LIME rows. This does not run new SHAP/LIME analyses; these files are the original archived results. The live explanation method is bounded word-deletion sensitivity, not SHAP or LIME.

## 6 — FastAPI

```powershell
python -m scripts.cc_phase_check 6
python -m uvicorn app.cc_api:app --host 127.0.0.1 --port 8001
```

Keep this terminal running. Open http://127.0.0.1:8001/docs and try GET /api/health. The server should report checkpoint availability and load the model lazily on first prediction. Try POST /api/predict with:

```json
{
  "clinical_text": "Synthetic adult with elevated glucose and documented type 2 diabetes mellitus.",
  "threshold": 0.95,
  "top_k": 3,
  "synthetic_only": true
}
```

Endpoints:
- GET /api/health, /api/models, /api/labels
- POST /api/predict, /api/predict/batch
- GET /api/explain?method=shap (or lime), POST /api/explain
- GET /api/compare, /api/metrics?section=final
- GET /api/history, /api/dataset/summary

## 7 — Dashboard

Open a new VS Code PowerShell terminal (keep the API terminal running).

```powershell
Set-Location 'E:\Partition_Tools\ClinicalCode-AI'
.\.venv\Scripts\Activate.ps1
python -m scripts.cc_phase_check 7
python -m streamlit run dashboard/clinicalcode_dashboard.py --server.address 127.0.0.1 --server.port 8502 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8502. Check each of the nine sidebar pages. In Prediction workspace, use the synthetic example and check the consent box. Check the returned prediction, confidence, top scores, and latency. Explore saved SHAP/LIME cases and the live bounded word-deletion method. Dashboard is local only; not an approved clinical application.

## 8 — Persistence

New PowerShell terminal:

```powershell
Set-Location 'E:\Partition_Tools\ClinicalCode-AI'
.\.venv\Scripts\Activate.ps1
python -m scripts.cc_phase_check 8
Invoke-RestMethod 'http://127.0.0.1:8001/api/history?limit=10' | ConvertTo-Json -Depth 4
```

Native metadata is stored at `artifacts/runtime/history.sqlite3`. No raw notes, tokens, embeddings, or full outputs are stored. History is limited to code, confidence, decision, threshold, UTC timestamp, and latency. Do not submit real clinical data. During Docker execution the store is PostgreSQL instead.

## 9 — Testing

With native API and dashboard still running, in the third terminal:

```powershell
python -m unittest discover -s tests -p test_clinicalcode_extension.py -v
python -m scripts.cc_live_smoke
```

Expected unit test result: 14 tests OK (mocked checkpoint, isolated test database). The live test calls the real local checkpoint via FastAPI and writes a timestamped JSON in artifacts/metrics. Example matches are actual observations, not a clinical accuracy estimate. Do not claim successful live prediction until the command returns its results. If a case differs from its expected code, report it honestly.

## 10 — Docker and PostgreSQL (optional after native verification)

Stop ONLY the ClinicalCode API and dashboard processes using Ctrl+C in their own terminals. Do not stop AgentWork-AI, Docker Desktop or other containers. Check ports and Docker storage.

```powershell
docker ps
Get-PSDrive C,E | Select-Object Name,Free
Get-NetTCPConnection -State Listen -LocalPort 8001,8502 -ErrorAction SilentlyContinue
```

Create a persistent local database password only once:

```powershell
if (!(Test-Path .env.clinicalcode)) {
  "CC_DB_PASSWORD=$([guid]::NewGuid().ToString('N'))" | Set-Content -Encoding ascii .env.clinicalcode
}
docker compose --env-file .env.clinicalcode -f compose.clinicalcode.yml config --quiet
docker compose --env-file .env.clinicalcode -f compose.clinicalcode.yml up -d --build
docker compose --env-file .env.clinicalcode -f compose.clinicalcode.yml ps
```

The first build may require several GB of Docker disk and network downloads. Python 3.12 CPU Torch, Transformers 4.x, FastAPI and Streamlit are installed in the image. The trained checkpoint and evidence remain on the host and mount read-only. Docker exposes API 8001 and dashboard 8502 on 127.0.0.1 only; the database has no published port. Never share the password file. Check API health, dashboard, and rerun the live smoke test from the native environment. If a build fails, the native version remains available. If desired, inspect logs:

```powershell
docker compose --env-file .env.clinicalcode -f compose.clinicalcode.yml logs --tail 80 api dashboard db
```

Stop only this stack when desired:

```powershell
docker compose --env-file .env.clinicalcode -f compose.clinicalcode.yml down
```

This preserves the PostgreSQL data volume. Do not add --volumes unless you intentionally want to delete database history.

## 11 — Git preparation

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\cc_git_ignore.ps1
python -m scripts.cc_phase_check 11
git status --short
git ls-files -- data models artifacts notebooks
```

If Git says this isn't a repository, run `git init` and then repeat the status commands. If the last command lists any sensitive or bulky assets, they are already tracked: do not push or publish until you review those paths and prior commits. .gitignore does not remove existing tracked files or history. Keep the model, archives, dataset, history, password files, and venv private unless distribution rights and privacy requirements are verified.

Selectively stage the new source and docs. Do not use git add . until the whole repository has been audited.

```powershell
git add app/cc_api.py app/cc_runtime.py app/cc_evidence.py app/cc_history.py
git add dashboard/clinicalcode_dashboard.py scripts/cc_phase_check.py scripts/cc_live_smoke.py scripts/cc_git_ignore.ps1 tests/test_clinicalcode_extension.py
git add clinicalcode.Dockerfile clinicalcode.Dockerfile.dockerignore compose.clinicalcode.yml requirements-clinicalcode-app.txt requirements-clinicalcode-container.txt docs/CLINICALCODE_GUIDE.md docs/CLINICALCODE_PORTFOLIO.md .gitignore
git diff --cached --stat
git diff --cached --name-only
```

Review staged files. If private files are present, stop. Otherwise `git commit -m "Add ClinicalCode research API and dashboard"`. This does not publish anything. To publish a complete source repository later, review the original inference/source files and their licensing, stage only approved source files, create a private GitHub repository first, and then configure its remote. The extension alone depends on the existing inference code and private verified checkpoint; do not describe it as self-contained.

## 12 — Final demo and portfolio

Follow docs/CLINICALCODE_PORTFOLIO.md. Perform a successful local demo, record the result (OBS or screenshots) and include synthetic-data limitations in your portfolio. Do not upload the patient-level evidence tables, checkpoint or password to social media. Public deployment and real clinical use are outside this patch.

## Known limitations

The archived metrics are reproduced from the source evidence, not recomputed on a new clinical cohort. The 1.0 synthetic scores are not evidence of real-world generalisation. Independent 40-case vignettes are synthetic and not expert-validated. RQ5's archived cutoff was 0.0 for a supplementary fit; the interactive 0.95 example is a separate demonstration choice. Live explanation is a bounded perturbation sensitivity method, not SHAP/LIME/attention. Only PubMedBERT is loaded live. Model availability checks do not guarantee that model loading will succeed. The native API binds loopback, and Docker publishes loopback only. No authentication, public deployment, or clinical validation is included.
