# FRAUDLENS: Credit Card Fraud Detection
### An Imbalance-Aware Comparative Study // AI Transaction Risk Intelligence

[![Live Application](https://img.shields.io/badge/Live_Demo-FraudLens_on_Render-6366F1?style=for-the-badge&logo=render&logoColor=white)](https://fraudlens-7on9.onrender.com/)
[![Python](https://img.shields.io/badge/Python-3.9+-38ff8e?style=for-the-badge&logo=python&logoColor=black)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-65f8ff?style=for-the-badge&logo=scikitlearn&logoColor=black)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-ff65d8?style=for-the-badge&logo=streamlit&logoColor=black)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-white?style=for-the-badge)](LICENSE)

**FraudLens** is an intelligent machine learning research project and interactive fraud investigation platform.

It investigates the challenge of **extreme class imbalance** in credit card transaction data, comparing an unweighted **Standard Logistic Regression baseline** against a **Cost-Sensitive Balanced Logistic Regression** (`class_weight="balanced"`) on the exact same held-out test data.

---

## Live Demo & Public Deployment

[![Open FraudLens Live](https://img.shields.io/badge/Open_Live_Application-fraudlens--7on9.onrender.com-10B981?style=for-the-badge)](https://fraudlens-7on9.onrender.com/)

- **Live Application:** https://fraudlens-7on9.onrender.com/
- **GitHub Repository:** https://github.com/SanjithTarigopula/FraudLens
- **Dataset:** https://github.com/SanjithTarigopula/FraudLens/releases/tag/dataset-v1
- **API Health Check:** https://fraudlens-7on9.onrender.com/api/health

### Deployment Architecture
FraudLens is publicly deployed on **Render's Free Web Service** using **Docker**:
- **Single-Origin Serving:** The built React frontend (`frontend/dist`) and FastAPI backend (`/api/*`) are served from the same application and origin.
- **Model Startup Loading:** Both trained Logistic Regression pipelines (`ml/artifacts/fraudlens_bundle.joblib`) are loaded during backend startup without retraining.
- **External Dataset Hosting:** The European Credit Card Fraud Detection dataset (`creditcard.csv`) is hosted separately via [GitHub Releases (`dataset-v1`)](https://github.com/SanjithTarigopula/FraudLens/releases/tag/dataset-v1) and fetched on startup when missing locally.
- **Health Check Endpoint:** The FastAPI backend exposes [`/api/health`](https://fraudlens-7on9.onrender.com/api/health) for uptime and readiness verification.

### Verified Production Configuration
| Property | Verified Value |
| :--- | :--- |
| **Dataset records** | `284,807` |
| **Features** | `30` |
| **Models loaded** | `baseline_lr`, `balanced_lr` |
| **Held-out test size** | `56,962` |
| **Backend health status** | `ok` |

> [!NOTE]
> **Render Free-Tier Limitations:**
> - The service can **spin down after inactivity**.
> - **Initial requests after sleeping** may take extra time while the container wakes up and prepares the runtime dataset index.
> - **Local filesystem storage is ephemeral** (`/tmp`).
> - **Prediction history stored in SQLite** may be lost after service restarts, sleeps, or redeployments.

---

## 1. Problem Statement & The "Accuracy Paradox"

In credit card transaction processing, fraudulent activity is an **extreme rare event**. Out of every 10,000 transactions, fewer than **18** represent unauthorized financial fraud.

- **The Accuracy Paradox**: If a naive machine learning classifier is programmed to blindly predict *"Legitimate"* for every single transaction, it achieves a superficially stellar **99.83% accuracy** while catching **0% of fraudulent attacks**!
- **Asymmetric Business Risk**: In financial banking systems:
  - A **False Negative (Missed Fraud)** causes immediate financial theft, chargeback processing fines, merchant dispute arbitrations, and regulatory compliance penalties (averaging **$500 to $1,500+** per incident).
  - A **False Positive (False Alarm)** is a minor operational friction—triggering an automated SMS verification OTP or push prompt to the customer's smartphone (averaging **$0.02 to $0.10**).
- **The Core Solution**: By applying cost-sensitive learning (`class_weight="balanced"`), the loss function penalizes missed fraud cases **~577 times more heavily**, elevating fraud recall from **63.27% to 91.84%** on standard laptop CPU hardware without requiring deep neural networks, complex resampling dependencies, or GPU hardware.

---

## 2. Formal Research Question

> *"How does class weighting affect fraud detection performance compared with an unweighted Logistic Regression baseline on the same held-out data?"*

---

## 3. Dataset Specifications

- **Source**: Kaggle European Credit Card Fraud Detection (ULB Machine Learning Group)
- **Temporal Window**: September 2013 transactions by European cardholders over 48 hours.
- **Total Records**: **284,807 transactions**
- **Input Features**: **30 numerical features** (`Time`, `V1` through `V28`, `Amount`)
- **Target Label**: **`Class`** (Binary: `0` = Legitimate, `1` = Fraudulent)
- **Class Breakdown**:
  - Legitimate ($Class=0$): **284,315** (99.8273%)
  - Fraudulent ($Class=1$): **492** (0.1727%)
  - Imbalance Severity: **1 fraud per 577.88 legitimate transactions**
- **Data Cleanliness**: 0 missing values, 1,081 duplicate transactions (preserved to maintain authentic shopping dynamics).
- **PCA Privacy Transformation**: Features `V1` to `V28` were transformed via Principal Component Analysis (PCA) by the dataset curators to comply with PCI-DSS cardholder confidentiality regulations.

---

## 4. Key Experimental Results (Held-Out Test Set)

Evaluated on **56,962 held-out transactions** (containing exactly **98 fraudulent cases**):

| Metric | Standard LR (Baseline) | Balanced LR (Cost-Sensitive) | Operational Impact |
| :--- | :---: | :---: | :--- |
| **Recall (Sensitivity)** | **63.27%** (62/98) | **91.84%** (90/98) | **+28.57% Catch Rate** (28 more frauds stopped) |
| **Missed Frauds (FN)** | **36 Missed** | **8 Missed** | **-77.78% Reduction in Financial Loss** |
| **Precision** | **82.67%** | **6.10%** | Expected trade-off under heavy penalty shift |
| **False Alarms (FP)** | **13** | **1,386** | Filtered by automated step-up 2FA/SMS verification |
| **F1-Score** | **0.7168** | **0.1144** | F1 harmonic mean penalizes low precision |
| **PR-AUC (Avg Precision)** | **0.7414** | **0.7190** | Highly consistent area under Precision-Recall curve |
| **ROC-AUC** | **0.9605** | **0.9721** | Global ranking discrimination capability |
| **Accuracy** | **99.91%** | **97.55%** | Proves accuracy paradox (lower accuracy = better security) |

---

## 5. Architectural Implementation Details

1. **Pipeline Encapsulation & Data Leakage Prevention**:
   All scaling (`StandardScaler`) is encapsulated inside `sklearn.pipeline.Pipeline` objects and fitted exclusively on `X_train`. The test set remains completely unseen until evaluation.
2. **Reproducible Stratified Partitioning**:
   An 80/20 stratified split (`stratify=y`, `random_state=42`) preserves the exact 0.1727% fraud ratio in both train (394 frauds) and test (98 frauds) partitions.
3. **No Resampling on Test Data**:
   Test set distribution is never modified or resampled, preserving authentic operational evaluation.
4. **Target Isolation**:
   The single-transaction testing console strictly strips `Class` before model ingestion, ensuring that ground-truth labels are only used for post-classification audit.

---

## 6. Project Structure

```text
FraudLens/
├── frontend/                          # React + Vite + Tailwind CSS + Recharts + Lucide React
│   ├── src/
│   │   ├── components/                # MetricCard, StatusPill, PageHeader, ConfusionMatrixGrid, FeatureContributionList
│   │   ├── hooks/                     # Reusable async data hooks
│   │   ├── layouts/                   # Minimalist dark SaaS AppShell
│   │   ├── pages/                     # 8 application pages (Overview, TransactionAnalyzer, BatchScanner,
│   │   │                              # ModelComparison, ThresholdLab, Explainability, AnalysisHistory, DatasetExplorer)
│   │   ├── services/api.js            # FastAPI REST client
│   │   └── utils/formatters.js        # Currency, percentage, and feature utilities
│   ├── package.json
│   └── vite.config.js
├── backend/                           # FastAPI + Uvicorn + Pydantic + SQLite
│   ├── app/
│   │   ├── main.py                    # Lifespan warm-up, CORS, and route mounting
│   │   ├── routes/                    # health, dataset, predictions, models, threshold, batch, explainability, history
│   │   ├── services/ml_service.py     # Authoritative ML pipeline & evaluation service
│   │   ├── models/registry.py         # Model metadata
│   │   ├── schemas/fraud.py           # Request validation schemas
│   │   └── database/repository.py     # SQLite persistence repository
│   ├── requirements.txt
│   └── run.py
├── ml/                                # Shared ML layer wrapping data_utils.py & model.py
│   ├── artifacts/                     # Cached scikit-learn pipelines & held-out evaluation bundle
│   ├── preprocessing/                 # Schema validation & explorer payloads
│   └── evaluation/                    # PR/ROC curve sampling, threshold simulation & explainability
├── data/
│   ├── creditcard.csv                 # 284,807 transaction records
│   └── analysis_history.db            # SQLite transaction analysis history (created at runtime)
├── docs/
│   ├── MIGRATION_PLAN.md              # Architecture audit & full-stack migration plan
│   ├── PROJECT_DOCUMENTATION.md       # Comprehensive project report
│   ├── TECHNICAL_EXPLANATION.md       # In-depth algorithmic explanation
│   └── VIVA_PREPARATION.md            # Viva questions and defense answers
├── start.sh                           # One-command local dev launcher (FastAPI + Vite)
├── Dockerfile                         # Single-origin production container build
├── .dockerignore                      # Docker build exclusions
├── render.yaml                        # Render Free Docker web service blueprint
├── app.py                             # Legacy/preserved Streamlit interface
├── data_utils.py                      # Data ingestion and validation utilities
├── model.py                           # ML pipelines, training, evaluation, explainability & batch scoring
├── history_db.py                      # SQLite analysis history persistence
├── icons.py                           # Lucide outline SVG helper for Streamlit
├── test_backend_api.py                # FastAPI endpoint, SPA routing & ML parity tests
├── test_fraudlens_v2_features.py      # Threshold simulator, batch CSV, explainability & AppTest suite
├── test_data_validation.py            # Unit tests for data loading
├── test_model_experiment.py           # Unit tests for ML pipeline & split
├── test_transaction_feature.py        # Unit tests for inference & isolation
└── README.md
```

---

## 7. Installation & Setup

### Prerequisites
- Python 3.9+
- Node.js 18+ and npm

### 1. Dataset Setup
Download the Kaggle European Credit Card Fraud Detection dataset (`creditcard.csv`, ~144 MB, 284,807 rows, 31 columns) from:
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file at:
```text
data/creditcard.csv
```
*(Large CSV datasets are excluded from Git via `.gitignore`, while the local copy is included in Docker builds unless overridden via `FRAUDLENS_DATA_PATH` or `FRAUDLENS_DATASET_URL`.)*

### 2. One-Command Local Development
Once Python and frontend dependencies are installed, launch both FastAPI (`8000`) and Vite (`5173`) with one command:
```bash
./start.sh
```
Open **`http://localhost:5173`**. Vite proxies `/api/*` requests to `http://127.0.0.1:8000`, and pressing `Ctrl+C` stops both servers cleanly.

### 3. Manual Python & Frontend Setup
```bash
# Create and activate the project virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install shared ML/Streamlit dependencies and FastAPI backend dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -r backend/requirements.txt

# Start the FastAPI backend on http://localhost:8000
.venv/bin/python backend/run.py
```

In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```

### 4. Unified Single-Origin Production Mode
In production, FastAPI serves the built React SPA (`frontend/dist`) and all `/api/*` endpoints from **one URL**:
```bash
# 1. Build optimized static React assets into frontend/dist/
npm --prefix frontend run build

# 2. Start the unified FastAPI + SPA server (default http://localhost:8000)
PORT=8000 .venv/bin/python backend/run.py
```
Nested React Router paths (such as `/analyzer`, `/models`, `/threshold`, `/batch`, `/explain`, `/history`, `/explorer`) fall back to `frontend/dist/index.html`, while `/api/*` routes always take priority.

### 5. Public Deployment on Render (Free Plan, Docker)
`Dockerfile`, `.dockerignore`, and `render.yaml` are configured for single-service Docker deployment on Render's **Free** plan (`plan: free`, no persistent disk required):
1. Ensure `ml/artifacts/fraudlens_bundle.joblib` is tracked and pushed to GitHub (`data/creditcard.csv` stays excluded via `.gitignore`).
2. Connect the repository in Render as a **Blueprint** (`render.yaml`) or **Web Service** using **Docker**.
3. Configure the environment variables (pre-populated in `render.yaml` except `FRAUDLENS_DATASET_URL`):
   - `FRAUDLENS_DB_PATH=/tmp/analysis_history.db` *(ephemeral storage — analysis history resets when the free service sleeps, restarts, or redeploys)*
   - `FRAUDLENS_DATA_PATH=/tmp/creditcard.csv`
   - `FRAUDLENS_BUNDLE_PATH=/app/ml/artifacts/fraudlens_bundle.joblib`
   - `FRAUDLENS_DATASET_URL=<direct https:// URL to creditcard.csv>`
   - `CORS_ORIGINS=https://your-service-name.onrender.com` *(optional for external origins)*
4. Render monitors `/api/health` and exposes the unified FraudLens app at a single HTTPS URL.

> [!NOTE]
> On Render's Free tier, instances can spin down after inactivity (causing slower initial requests on wake-up), and `/tmp` filesystem storage is ephemeral—meaning cached dataset files and SQLite prediction history (`/tmp/analysis_history.db`) may be reset after restarts or redeployments.

### 6. Legacy Streamlit Interface (Retained for Compatibility)
```bash
.venv/bin/streamlit run app.py
# Or in headless/sandboxed environments:
HOME=/tmp .venv/bin/streamlit run app.py --server.port=8501
```

---

## 8. Application Pages & Capabilities

The React + Tailwind SaaS interface (`#09090B` main background, `#111114` secondary, `#19191E` cards, `Inter` + `JetBrains Mono`) provides eight dedicated pages backed by FastAPI:

1. **Overview**: Hero quick-analyze prompt bar, live SQLite application analysis metrics & detection trend chart, held-out test-set benchmark card, and reference dataset statistics.
2. **Transaction Analyzer**: Dataset row lookup, 30-feature editor (`Time`, `V1`–`V28`, `Amount`), conversational prompt bar, adjustable threshold, dual-model comparison, local log-odds explanations, and SQLite history persistence.
3. **Batch Scanner**: CSV upload with strict schema & value validation, 50-row sample generator, dual-model batch scoring, prediction filtering, and CSV export.
4. **Model Comparison**: Held-out metrics table, side-by-side confusion matrices, grouped metric bars, PR & ROC curves, and precision-recall trade-off analysis.
5. **Threshold Lab**: Live classification threshold simulator (`0.05`–`0.95`) computing Precision, Recall, F1, TP, FP, FN, TN, sweep curves, and dynamic confusion matrices without retraining.
6. **Explainability**: Exact additive log-odds feature contributions for any transaction alongside global standardized model coefficients and explicit non-causation context.
7. **Analysis History**: Persistent SQLite audit trail with search, prediction filter, detail inspector, and history clearing.
8. **Dataset Explorer**: Class distribution chart, PCA privacy documentation, log-transformed amount density & percentile comparison, and class-filtered transaction preview.

---

## 9. Running Automated Tests

FraudLens includes five automated test suites verifying the ML core, FastAPI endpoints, and Streamlit compatibility:

```bash
# 1. Data ingestion & validation
.venv/bin/python test_data_validation.py

# 2. ML pipeline & leakage checks
.venv/bin/python test_model_experiment.py

# 3. Single-transaction inference, explainability & Streamlit AppTest
.venv/bin/python test_transaction_feature.py

# 4. Threshold simulator, batch CSV, SQLite & Streamlit AppTest
.venv/bin/python test_fraudlens_v2_features.py

# 5. FastAPI backend endpoints, SPA fallback & ML parity
.venv/bin/python test_backend_api.py
```

---

## 10. Technical Documentation Suite

Comprehensive technical documentation has been prepared inside the `docs/` folder:
- **`docs/MIGRATION_PLAN.md`**: Full-stack architecture audit and migration blueprint.
- **`docs/PROJECT_DOCUMENTATION.md`**: Formal project report covering literature survey, methodology, algorithms, and results.
- **`docs/TECHNICAL_EXPLANATION.md`**: Deep-dive technical explanation of code files, logistic regression mathematics, and loss weighting.
- **`docs/VIVA_PREPARATION.md`**: 15 essential viva questions and beginner-friendly answers for project presentation.

---

## 11. Security Disclaimer

FraudLens is an **academic demonstration and educational research prototype** designed to study class-imbalance mitigation techniques in machine learning. It is **not** a production banking fraud prevention system. Production financial systems incorporate real-time streaming architectures, behavioral biometrics, device fingerprinting, geolocation velocity, and dynamic adaptive decision thresholds.

---

## 12. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
