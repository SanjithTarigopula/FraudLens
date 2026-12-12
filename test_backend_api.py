"""
test_backend_api.py
===================
End-to-end verification of the FraudLens FastAPI backend using TestClient.
Verifies health, dataset endpoints, single & dual predictions matching model.py
bit-for-bit, threshold simulation, batch CSV validation/scoring, explainability,
and SQLite history persistence.
"""

import io
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.main import app  # noqa: E402
from data_utils import load_dataset  # noqa: E402
from model import TRANSACTION_FEATURE_ORDER, predict_transaction, run_experiment  # noqa: E402


def run_backend_tests():
    client = TestClient(app)

    # 1. Health check
    r_health = client.get("/api/health")
    assert r_health.status_code == 200, r_health.text
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["total_transactions"] == 284807
    assert h["held_out_test_size"] == 56962
    assert set(h["models_loaded"]) == {"balanced_lr", "baseline_lr"}
    print("[PASS] /api/health")

    # 2. Dataset stats, preview, presets, sample
    r_stats = client.get("/api/dataset/stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert stats["summary"]["fraud_count"] == 492
    assert len(stats["feature_order"]) == 30

    r_prev = client.get("/api/dataset/preview?class_filter=fraud&limit=5")
    assert r_prev.status_code == 200
    assert len(r_prev.json()["rows"]) == 5

    r_sample = client.get("/api/dataset/sample/541")
    assert r_sample.status_code == 200
    sample_541 = r_sample.json()
    assert sample_541["isolated_ground_truth"] == 1
    assert "Class" not in sample_541["features"]
    print("[PASS] /api/dataset/*")

    # 3. Single & Dual prediction parity with model.py
    df = load_dataset()
    exp = run_experiment(df)
    expected_bal = predict_transaction(
        exp["balanced_model"], df[TRANSACTION_FEATURE_ORDER].iloc[[541]], "balanced_lr", "Balanced"
    )
    expected_base = predict_transaction(
        exp["baseline_model"], df[TRANSACTION_FEATURE_ORDER].iloc[[541]], "baseline_lr", "Baseline"
    )

    r_cmp = client.post(
        "/api/predict/compare",
        json={
            "features": sample_541["features"],
            "model_key": "balanced_lr",
            "threshold": 0.50,
            "row_index": 541,
            "save_to_history": True,
        },
    )
    assert r_cmp.status_code == 200, r_cmp.text
    cmp_data = r_cmp.json()
    assert cmp_data["models"]["balanced_lr"]["predicted_class"] == expected_bal["predicted_class"] == 1
    assert np.isclose(cmp_data["models"]["balanced_lr"]["fraud_probability"], expected_bal["fraud_probability"])
    assert cmp_data["models"]["baseline_lr"]["predicted_class"] == expected_base["predicted_class"] == 0
    assert np.isclose(cmp_data["models"]["baseline_lr"]["fraud_probability"], expected_base["fraud_probability"])
    assert cmp_data["audit"]["ground_truth"] == 1
    assert cmp_data["analysis_id"] is not None
    saved_id = cmp_data["analysis_id"]

    # Invalid prediction input -> 422
    bad_features = dict(sample_541["features"])
    bad_features["Amount"] = -10.0
    r_bad = client.post("/api/predict", json={"features": bad_features, "model_key": "balanced_lr"})
    assert r_bad.status_code == 422
    # Reject Class target leak, missing feature, out-of-range threshold, and invalid sample index
    leak_features = {**sample_541["features"], "Class": 1}
    assert client.post("/api/predict", json={"features": leak_features, "model_key": "balanced_lr"}).status_code == 422
    assert client.post("/api/predict/compare", json={"features": leak_features, "model_key": "balanced_lr"}).status_code == 422

    missing_features = {k: v for k, v in sample_541["features"].items() if k != "Amount"}
    assert client.post("/api/predict", json={"features": missing_features, "model_key": "balanced_lr"}).status_code == 422
    assert client.post("/api/predict", json={"features": sample_541["features"], "threshold": 1.5}).status_code == 422
    assert client.get("/api/dataset/sample/99999999").status_code == 404

    # CORS check: allow localhost:5173 and exclude unauthorized origin
    r_cors_ok = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert r_cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r_cors_bad = client.options(
        "/api/health",
        headers={"Origin": "https://untrusted.example", "Access-Control-Request-Method": "GET"},
    )
    assert r_cors_bad.headers.get("access-control-allow-origin") is None

    # Prompt parser resilience even when current_features contains invalid values
    r_prompt = client.post(
        "/api/predict/parse-prompt",
        json={
            "prompt": "V14=-6.5 Amount=1200",
            "current_features": {"Amount": "invalid_str", "Time": ""},
            "model_key": "balanced_lr",
        },
    )
    assert r_prompt.status_code == 200, r_prompt.text
    assert r_prompt.json()["features"]["V14"] == -6.5
    assert r_prompt.json()["features"]["Amount"] == 1200.0
    print("[PASS] /api/predict & /api/predict/compare parity + validation + prompt resilience")

    # 4. Explainability
    r_exp = client.post("/api/explain", json={"features": sample_541["features"], "model_key": "balanced_lr", "top_k": 6})
    assert r_exp.status_code == 200
    exp_data = r_exp.json()
    assert len(exp_data["top_contributors"]) == 6
    assert len(exp_data["global_coefficients"]) == 30
    prob_check = 1.0 / (1.0 + np.exp(-exp_data["logit"]))
    assert np.isclose(prob_check, expected_bal["fraud_probability"], atol=1e-6)
    print("[PASS] /api/explain")

    # 5. Model Metrics & Threshold Simulator
    r_models = client.get("/api/models/metrics")
    assert r_models.status_code == 200
    m_data = r_models.json()
    assert m_data["test_set_size"] == 56962
    assert m_data["actual_frauds"] == 98
    assert np.isclose(m_data["models"]["balanced_lr"]["recall"], exp["results_balanced"]["recall"], atol=1e-5)

    r_thr = client.get("/api/threshold/evaluate?threshold=0.25")
    assert r_thr.status_code == 200
    t_data = r_thr.json()
    assert t_data["threshold"] == 0.25
    assert t_data["balanced_lr"]["tp"] + t_data["balanced_lr"]["fn"] == 98
    assert t_data["balanced_lr"]["fp"] + t_data["balanced_lr"]["tn"] == 56864
    print("[PASS] /api/models/metrics & /api/threshold/evaluate")

    # 6. Batch CSV Scanner
    r_sample_csv = client.get("/api/batch/sample-csv")
    assert r_sample_csv.status_code == 200
    r_batch = client.post(
        "/api/batch/predict",
        files={"file": ("sample.csv", io.BytesIO(r_sample_csv.content), "text/csv")},
        data={"threshold": "0.50"},
    )
    assert r_batch.status_code == 200, r_batch.text
    b_data = r_batch.json()
    assert b_data["summary"]["valid_transactions"] == 50
    assert len(b_data["results"]) == 50

    # Reject incompatible CSV
    r_bad_csv = client.post(
        "/api/batch/predict",
        files={"file": ("bad.csv", io.BytesIO(b"Time,Amount\n1,10\n"), "text/csv")},
        data={"threshold": "0.50"},
    )
    assert r_bad_csv.status_code == 422

    # Reject non-CSV extension and non-UTF8 bytes cleanly
    r_non_csv = client.post(
        "/api/batch/predict",
        files={"file": ("payload.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"threshold": "0.50"},
    )
    assert r_non_csv.status_code == 422
    r_binary = client.post(
        "/api/batch/predict",
        files={"file": ("binary.csv", io.BytesIO(b"\xff\xfe\x00\x80"), "text/csv")},
        data={"threshold": "0.50"},
    )
    assert r_binary.status_code == 422

    # Reject header-only empty CSV and out-of-range batch threshold
    header_only = (",".join(TRANSACTION_FEATURE_ORDER) + "\n").encode("utf-8")
    assert (
        client.post(
            "/api/batch/predict",
            files={"file": ("empty_rows.csv", io.BytesIO(header_only), "text/csv")},
            data={"threshold": "0.50"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/batch/predict",
            files={"file": ("sample.csv", io.BytesIO(r_sample_csv.content), "text/csv")},
            data={"threshold": "nan"},
        ).status_code
        == 422
    )
    print("[PASS] /api/batch/*")

    # 7. History endpoints, SQLi resilience, 404 check & cleanup
    r_sqli = client.get("/api/history?search=' OR 1=1 --")
    assert r_sqli.status_code == 200
    assert r_sqli.json()["records"] == []
    assert client.get("/api/history/ANL-DOES-NOT-EXIST").status_code == 404
    assert client.get("/api/threshold/evaluate?threshold=1.2").status_code == 422

    r_hist = client.get(f"/api/history?search={saved_id}")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["records"]) >= 1

    r_detail = client.get(f"/api/history/{saved_id}")
    assert r_detail.status_code == 200
    assert r_detail.json()["analysis_id"] == saved_id

    r_del = client.delete("/api/history")
    assert r_del.status_code == 200
    print("[PASS] /api/history/*")

    # 8. FRAUDLENS_DB_PATH environment override verification
    import history_db

    with tempfile.TemporaryDirectory() as tmp_dir:
        custom_db = Path(tmp_dir) / "nested" / "custom_history.db"
        prev_db_env = os.environ.get("FRAUDLENS_DB_PATH")
        os.environ["FRAUDLENS_DB_PATH"] = str(custom_db)
        try:
            history_db.init_db()
            assert custom_db.exists(), "FRAUDLENS_DB_PATH did not create SQLite database at custom path"
            temp_id = history_db.save_analysis_record(
                transaction_amount=42.5,
                model_used="Balanced Logistic Regression",
                model_key="balanced",
                predicted_class=0,
                prediction_label="Legitimate",
                fraud_probability=0.05,
                threshold=0.5,
                source_label="Env Override Test",
            )
            fetched = history_db.get_analysis_record(temp_id)
            assert fetched is not None and fetched["analysis_id"] == temp_id
        finally:
            if prev_db_env is None:
                os.environ.pop("FRAUDLENS_DB_PATH", None)
            else:
                os.environ["FRAUDLENS_DB_PATH"] = prev_db_env
    print("[PASS] FRAUDLENS_DB_PATH override")

    # 9. Unified SPA serving, nested routes & /api/* priority
    from app.main import FRONTEND_DIST_DIR

    assert (FRONTEND_DIST_DIR / "index.html").is_file(), (
        f"Expected built frontend at {FRONTEND_DIST_DIR}. Run npm --prefix frontend run build first."
    )
    for spa_route in ("/", "/models", "/threshold", "/analyzer/nested"):
        r_spa = client.get(spa_route)
        assert r_spa.status_code == 200, f"{spa_route} returned {r_spa.status_code}"
        assert "text/html" in r_spa.headers.get("content-type", "")
        assert "FraudLens" in r_spa.text and '<div id="root">' in r_spa.text

    asset_files = list((FRONTEND_DIST_DIR / "assets").glob("*.js"))
    assert asset_files, "Expected compiled JS asset inside frontend/dist/assets"
    r_asset = client.get(f"/assets/{asset_files[0].name}")
    assert r_asset.status_code == 200

    r_api_missing = client.get("/api/nonexistent")
    assert r_api_missing.status_code == 404
    assert r_api_missing.json().get("detail") == "API endpoint not found."
    print("[PASS] Unified SPA fallback & /api/* priority")

    # 10. Streaming DatasetStore & multi-chunk batch parity verification
    from data_utils import get_dataset_summary
    from ml.preprocessing.pipeline import compute_amount_distribution_payload, get_dataset_preview_rows
    from model import predict_batch_transactions, validate_and_prepare_batch_df

    df_full = load_dataset()
    expected_summary = get_dataset_summary(df_full)
    actual_stats = client.get("/api/dataset/stats").json()
    assert actual_stats["summary"] == expected_summary, (
        f"Summary mismatch: {actual_stats['summary']} vs {expected_summary}"
    )
    assert actual_stats["amount_distribution"] == compute_amount_distribution_payload(df_full)

    for cls_filter in ("all", "legitimate", "fraud"):
        actual_prev = client.get(f"/api/dataset/preview?class_filter={cls_filter}&limit=50").json()["rows"]
        expected_prev = get_dataset_preview_rows(df_full, class_filter=cls_filter, limit=50)
        assert actual_prev == expected_prev, f"Preview mismatch for {cls_filter}"

    for test_idx in (0, 541, 623, 4920, 12345, 284806):
        s_json = client.get(f"/api/dataset/sample/{test_idx}").json()
        assert s_json["isolated_ground_truth"] == int(df_full["Class"].iloc[test_idx])
        for col in TRANSACTION_FEATURE_ORDER:
            assert np.isclose(s_json["features"][col], float(df_full[col].iloc[test_idx]), rtol=1e-12, atol=1e-12)

    # Multi-chunk batch (>5,000 rows) with invalid rows across chunk boundary
    chunk_test_df = df_full.iloc[:6000].copy()
    chunk_test_df.iloc[12, chunk_test_df.columns.get_loc("Amount")] = -5.0  # Chunk 0 invalid
    chunk_test_df.iloc[5250, chunk_test_df.columns.get_loc("Time")] = -1.0  # Chunk 1 invalid
    csv_payload = chunk_test_df.to_csv(index=False).encode("utf-8")

    r_multi = client.post(
        "/api/batch/predict",
        files={"file": ("multi_chunk.csv", io.BytesIO(csv_payload), "text/csv")},
        data={"threshold": "0.50"},
    )
    assert r_multi.status_code == 200, r_multi.text
    multi_json = r_multi.json()

    prep_ref = validate_and_prepare_batch_df(chunk_test_df)
    ref_out = predict_batch_transactions(
        features_df=prep_ref["features_df"],
        baseline_pipeline=exp["baseline_model"],
        balanced_pipeline=exp["balanced_model"],
        threshold=0.50,
        isolated_class=prep_ref["isolated_class"],
    )
    assert multi_json["summary"]["total_uploaded_rows"] == 6000
    assert multi_json["summary"]["valid_transactions"] == ref_out["total_transactions"] == 5998
    assert multi_json["summary"]["invalid_row_indices"] == [12, 5250]
    assert multi_json["summary"]["balanced_fraud_count"] == ref_out["balanced_fraud_count"]
    assert multi_json["summary"]["standard_fraud_count"] == ref_out["standard_fraud_count"]
    assert multi_json["results"][0]["Row_Index"] == 0
    assert multi_json["results"][-1]["Row_Index"] == 5999
    assert np.isclose(
        multi_json["results"][541 - 1]["Balanced_Fraud_Prob"],  # index 541 shifted by skipped row 12
        float(ref_out["results_df"].loc[ref_out["results_df"]["Row_Index"] == 541, "Balanced_Fraud_Prob"].iloc[0]),
        atol=1e-6,
    )
    print("[PASS] Streaming DatasetStore & multi-chunk batch parity verified")
    print("\n[SUCCESS] ALL FASTAPI BACKEND TESTS PASSED!")


if __name__ == "__main__":
    run_backend_tests()
