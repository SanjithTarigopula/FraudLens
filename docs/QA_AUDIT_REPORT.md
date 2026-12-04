# FraudLens 2.0 — Senior ML & Full-Stack QA Audit Report

**Audit Date:** 2026-12-04  
**Scope:** ML correctness, evaluation methodology, additive log-odds explainability, FastAPI API reliability & security, React frontend reliability, and automated test coverage.

---

## 1. ML Correctness & Experimental Methodology

- **Stratified Split & Zero Leakage:** `model.py` (`create_stratified_split`) splits `284,807` transactions 80/20 (`227,845` train / `56,962` test, `stratify=y`, `random_state=42`) with `0` index overlap. Both models share the identical held-out test split, and the test set is never resampled.
- **Training-Only Preprocessing:** `StandardScaler` is encapsulated inside each `sklearn.pipeline.Pipeline` and fitted strictly on `X_train` (`StandardScaler.mean_` verified against `X_train`, not full dataset `X`).
- **Imbalance Handling:** Standard Logistic Regression (`class_weight=None`) vs. Balanced Logistic Regression (`class_weight="balanced"`).
- **Artifact & Batch Consistency:** Verified `ml/artifacts/fraudlens_bundle.joblib` matches `model.run_experiment(df)` probabilities within `1e-12`, and `predict_batch_transactions()` matches `predict_transaction()` row-by-row across thresholds `0.25`, `0.50`, and `0.80`.

## 2. Model Evaluation & Accuracy Paradox

All metrics are computed from held-out `X_test` (`N = 56,962`, `98` frauds) at default `0.50` cutoff:
- **Standard LR:** Recall `63.27%` (62/98), Precision `82.67%`, F1 `0.7168`, PR-AUC `0.7414`, ROC-AUC `0.9605`, Accuracy `99.91%`, FN `36`, FP `13`.
- **Balanced LR:** Recall `91.84%` (90/98), Precision `6.10%`, F1 `0.1144`, PR-AUC `0.7190`, ROC-AUC `0.9721`, Accuracy `97.55%`, FN `8`, FP `1,386`.
- **Accuracy Paradox:** Because fraud prevalence is `0.1727%`, predicting Legitimate everywhere yields `99.83%` accuracy with `0%` fraud detection. Added explicit documentation on `ModelComparisonPage.jsx` alongside Recall, Precision, F1, PR-AUC, and ROC-AUC.

## 3. Explainability

- `explain_transaction_prediction` computes exact additive log-odds contributions $c_i = w_i \cdot x_{\text{scaled}, i}$ around the fitted intercept.
- Verified `expl["logit"]` matches `pipeline.decision_function(X_row)[0]` within `1e-9` and `sigmoid(logit)` matches `predict_proba(X_row)[0, 1]` within `1e-9`.
- Non-causation disclaimers are surfaced in API responses, `TransactionAnalyzerPage.jsx`, and `ExplainabilityPage.jsx`.

## 4. Issues Fixed During Audit

1. **Strict API Response Schemas (`backend/app/schemas/fraud.py` & `backend/app/routes/*.py`):** Added Pydantic `response_model` contracts to all FastAPI endpoints plus input bounds (`prompt` max 500 chars, `source_label` max 120 chars, `row_index >= 0`, finite `threshold` validator).
2. **Hardened CORS & Global Exception Handling (`backend/app/main.py`):** Restricted CORS to `GET`, `POST`, `DELETE`, `OPTIONS` with `Content-Type`/`Accept` headers (`allow_credentials=False`) and added a global exception handler so unhandled server exceptions return generic `500` JSON without leaking tracebacks or file paths.
3. **Batch & Threshold Bounds (`backend/app/services/ml_service.py`):** Added explicit `math.isfinite` threshold checks, `MAX_BATCH_COLUMNS = 200`, and `MAX_BATCH_ROWS = 100_000` guards in `score_batch_csv`.
4. **Frontend Resilience (`frontend/src/services/api.js`, `OverviewPage.jsx`, `ExplainabilityPage.jsx`, `ModelComparisonPage.jsx`):**
   - Added 15s `AbortController` timeout and clear network-offline errors in `api.js`.
   - Added `try/catch` error handling on Overview quick-scenario pills.
   - Added a one-click **Reset to Verified Row #541** recovery button on `ExplainabilityPage.jsx` error banners.
   - Added **Why Accuracy Alone Misleads** explanation card on `ModelComparisonPage.jsx`.

## 5. Automated Test Results

All five Python test suites and the Vite production build passed after code fixes:
- `test_data_validation.py` — 6/6 data integrity & error tests passed.
- `test_model_experiment.py` — feature isolation, 80/20 stratified split, scaler isolation, and held-out evaluation checks passed.
- `test_transaction_feature.py` — inference, feature order, validation, explainability consistency, and Streamlit `AppTest` checks passed.
- `test_fraudlens_v2_features.py` — threshold simulator accuracy/monotonicity, batch vs. single parity (`0.25`, `0.50`, `0.80`), `decision_function` explainability parity, SQLite CRUD, and Streamlit v2 `AppTest` checks passed.
- `test_backend_api.py` — FastAPI `TestClient` suite passed (including response schema validation, `Class` leak rejection, missing features, CORS origin checks, SQLi search safety, `404` handling, header-only CSV rejection, and `nan` threshold rejection).
- `npm --prefix frontend run build` — Vite production bundle built cleanly (`dist/index.html`, CSS, JS).
