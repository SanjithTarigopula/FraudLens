# FraudLens 2.0 — Full-Stack Architecture Audit & Migration Plan

## 1. Existing Project Audit

### Core Python Modules
| File | Responsibility | Status During Migration |
| :--- | :--- | :--- |
| `data_utils.py` | Safe loading of `data/creditcard.csv` (284,807 rows, 31 columns), binary `Class` verification, dataset summary stats, stratified split helpers. | Preserved intact; wrapped by `ml/preprocessing/`. |
| `model.py` | Authoritative ML pipeline: `StandardScaler` + `LogisticRegression` (Standard unweighted & `class_weight="balanced"`), stratified 80/20 split (`random_state=42`), held-out evaluation (`N = 56,962`, `98` frauds), single/batch prediction, exact additive log-odds explainability, and vectorized threshold evaluation. | Preserved intact; exposed cleanly through `ml/` and `backend/app/services/`. |
| `history_db.py` | SQLite persistence (`data/analysis_history.db`) for analysis IDs, timestamps, amounts, models, predictions, probabilities, thresholds, and top feature drivers. | Preserved intact; wrapped by `backend/app/database/`. |
| `app.py` | Original Streamlit UI (`Overview`, `Dataset Explorer`, `Model Comparison`, `Test a Transaction`, `Batch Scanner`, `Help`). | Preserved untouched until full-stack migration is verified. |
| `icons.py` | Lucide outline SVG helper for Streamlit. | Preserved for Streamlit fallback. |
| `test_*.py` | 4 automated verification suites (`test_data_validation.py`, `test_model_experiment.py`, `test_transaction_feature.py`, `test_fraudlens_v2_features.py`). | Preserved and kept passing throughout migration. |

### Model & Artifact Audit
- **Active Authoritative Pipelines** (`model.py` `run_experiment(df)`):
  - **Standard Logistic Regression** (`Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(class_weight=None, random_state=42, max_iter=1000, solver='lbfgs'))])`):
    - Held-out Recall: **63.27%** (62/98), Precision: **82.67%**, F1: **0.7168**, PR-AUC: **0.7414**, ROC-AUC: **0.9605**, FN: **36**, FP: **13**.
  - **Balanced Logistic Regression** (`Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000, solver='lbfgs'))])`):
    - Held-out Recall: **91.84%** (90/98), Precision: **6.10%**, F1: **0.1144**, PR-AUC: **0.7190**, ROC-AUC: **0.9721**, FN: **8**, FP: **1,386**.
- **Legacy `models/*.joblib` Snapshot**: Older Oct 29 draft using `RobustScaler` on `['Time', 'Amount']` only (`64.29%` baseline recall). Retained untouched; `ml/artifacts/` stores the authoritative `Pipeline` objects produced by `model.py` so inference matches `test_model_experiment.py` and `test_transaction_feature.py` bit-for-bit.

---

## 2. Target Full-Stack Architecture

```text
FraudLens/
├── frontend/                  # React + Vite + Tailwind CSS + Recharts + Lucide React
│   ├── src/
│   │   ├── components/        # MetricCard, StatusPill, Navbar, FeatureContributionChart, ConfusionMatrixGrid
│   │   ├── hooks/             # useAsyncData, useDebounce
│   │   ├── layouts/           # AppShell (minimalist #09090B SaaS layout)
│   │   ├── pages/             # 8 dedicated views:
│   │   │                      #   1. Overview
│   │   │                      #   2. TransactionAnalyzer
│   │   │                      #   3. BatchScanner
│   │   │                      #   4. ModelComparison
│   │   │                      #   5. ThresholdLab
│   │   │                      #   6. Explainability
│   │   │                      #   7. AnalysisHistory
│   │   │                      #   8. DatasetExplorer
│   │   ├── services/          # FastAPI HTTP client (api.js)
│   │   ├── utils/             # Formatters and prompt/feature helpers
│   │   └── App.jsx
│   ├── package.json
│   └── vite.config.js
│
├── backend/                   # FastAPI + Uvicorn + Pydantic + SQLite
│   ├── app/
│   │   ├── main.py            # FastAPI lifespan, CORS, router mounting
│   │   ├── routes/            # health, dataset, predictions, models, threshold, batch, history, explainability
│   │   ├── services/          # ml_service.py (loads ml/ pipelines, runs inference & metrics)
│   │   ├── models/            # domain helpers / registry definitions
│   │   ├── schemas/           # Pydantic request/response contracts
│   │   └── database/          # SQLite repository wrapping history_db
│   ├── requirements.txt
│   └── run.py
│
├── ml/                        # Shared ML engine reusing data_utils.py & model.py
│   ├── artifacts/             # Serialized authoritative Pipeline & held-out eval bundle
│   ├── preprocessing/         # Validation & feature order wrappers
│   └── evaluation/            # Metrics, PR/ROC curves, threshold sweep helpers
│
├── data/                      # creditcard.csv & analysis_history.db
└── (existing Streamlit files preserved)
```

---

## 3. Incremental Migration Sequence

1. **ML Layer (`ml/`)**: Expose `data_utils.py` and `model.py` through `ml/preprocessing/`, `ml/evaluation/`, and cached `ml/artifacts/` (`joblib`), verifying exact parity with `model.py`.
2. **Backend (`backend/`)**: Implement Pydantic schemas, SQLite repository, ML service, and FastAPI routes (`/api/health`, `/api/dataset/*`, `/api/predict`, `/api/predict/compare`, `/api/models/metrics`, `/api/threshold/*`, `/api/batch/*`, `/api/explain`, `/api/history/*`). Verify backend startup and all endpoints via `TestClient` / `pytest` before building the frontend.
3. **Frontend (`frontend/`)**: Initialize Vite + React + Tailwind CSS + Recharts + Lucide React, configure API service layer + Vite proxy / CORS, and implement all 8 SaaS pages matching `#09090B` / `#111114` / `#19191E` aesthetics.
4. **End-to-End Verification**: Run backend API tests, frontend production build (`npm run build`), live server smoke tests, and all existing Streamlit tests to verify zero regressions.
