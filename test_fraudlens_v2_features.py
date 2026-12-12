"""
test_fraudlens_v2_features.py
=============================
Comprehensive verification suite for FraudLens feature upgrades:
1. Threshold Simulator accuracy & consistency with sklearn metrics.
2. Batch CSV validation (missing cols, empty, Class isolation, partial invalid rows)
   and dual-model batch predictions matching single-row predictions.
3. Explainable AI log-odds consistency & global model coefficients.
4. SQLite Analysis History CRUD, search, prediction filter, summary, and clear.
5. Full Streamlit AppTest coverage across all 6 pages and interactive controls.
"""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from data_utils import load_dataset
from history_db import (
    init_db,
    save_analysis_record,
    list_analysis_records,
    get_analysis_record,
    get_history_summary,
    clear_analysis_history,
)
from model import (
    TRANSACTION_FEATURE_ORDER,
    run_experiment,
    predict_transaction,
    explain_transaction_prediction,
    get_model_coefficients,
    evaluate_at_threshold,
    compute_threshold_sweep,
    validate_and_prepare_batch_df,
    predict_batch_transactions,
)


def test_threshold_simulator():
    print("\n--- Test 1: Threshold Simulator Accuracy ---")
    df = load_dataset()
    exp = run_experiment(df)
    y_test = exp["y_test"]
    res_base = exp["results_baseline"]
    res_bal = exp["results_balanced"]

    # At threshold 0.50, evaluate_at_threshold must match evaluate_model exact counts
    m_base_50 = evaluate_at_threshold(y_test, res_base["y_proba"], 0.50)
    m_bal_50 = evaluate_at_threshold(y_test, res_bal["y_proba"], 0.50)
    assert m_base_50["tp"] == res_base["tp"] and m_base_50["fp"] == res_base["fp"]
    assert m_base_50["fn"] == res_base["fn"] and m_base_50["tn"] == res_base["tn"]
    assert m_bal_50["tp"] == res_bal["tp"] and m_bal_50["fp"] == res_bal["fp"]
    assert np.isclose(m_bal_50["recall"], res_bal["recall"])

    # Lowering threshold should monotonically increase or maintain TP & FP
    m_bal_20 = evaluate_at_threshold(y_test, res_bal["y_proba"], 0.20)
    m_bal_80 = evaluate_at_threshold(y_test, res_bal["y_proba"], 0.80)
    assert m_bal_20["tp"] >= m_bal_50["tp"] >= m_bal_80["tp"]
    assert m_bal_20["fp"] >= m_bal_50["fp"] >= m_bal_80["fp"]
    assert m_bal_20["recall"] >= m_bal_50["recall"] >= m_bal_80["recall"]

    sweep = compute_threshold_sweep(y_test, res_base["y_proba"], res_bal["y_proba"], thresholds=[0.20, 0.50, 0.80])
    assert len(sweep) == 3
    print("  [PASS] Threshold metrics & monotonicity verified against held-out test probabilities.")


def test_batch_csv_validation_and_scoring():
    print("\n--- Test 2: Batch CSV Validation & Dual-Model Scoring ---")
    df = load_dataset()
    exp = run_experiment(df)

    # 1. Missing required columns -> ValueError
    try:
        validate_and_prepare_batch_df(pd.DataFrame({"Time": [0.0], "Amount": [10.0]}))
        raise AssertionError("Expected ValueError for missing columns")
    except ValueError as err:
        assert "Incompatible CSV schema" in str(err)

    # 2. Empty DataFrame -> ValueError
    try:
        validate_and_prepare_batch_df(pd.DataFrame(columns=TRANSACTION_FEATURE_ORDER))
        raise AssertionError("Expected ValueError for empty CSV")
    except ValueError as err:
        assert "0 rows" in str(err)

    # 3. Valid mixed batch with Class present + 1 invalid row
    sample = pd.concat([df.iloc[[541, 623, 0, 100]]], axis=0).copy()
    bad_row = sample.iloc[[0]].copy()
    bad_row["Amount"] = -25.0
    mixed = pd.concat([sample, bad_row], ignore_index=True)

    prep = validate_and_prepare_batch_df(mixed)
    assert prep["total_uploaded_rows"] == 5
    assert prep["valid_rows_count"] == 4
    assert prep["skipped_rows_count"] == 1
    assert prep["invalid_row_indices"] == [4]
    assert prep["isolated_class"] is not None
    assert "Class" not in prep["features_df"].columns

    batch_out = predict_batch_transactions(
        features_df=prep["features_df"],
        baseline_pipeline=exp["baseline_model"],
        balanced_pipeline=exp["balanced_model"],
        threshold=0.50,
        isolated_class=prep["isolated_class"],
    )
    res_df = batch_out["results_df"]
    assert len(res_df) == 4
    assert "Isolated_Ground_Truth" in res_df.columns

    # Verify batch row parity against single-row predictions at multiple thresholds
    for thr in (0.25, 0.50, 0.80):
        thr_batch = predict_batch_transactions(
            features_df=prep["features_df"],
            baseline_pipeline=exp["baseline_model"],
            balanced_pipeline=exp["balanced_model"],
            threshold=thr,
        )
        for row_pos, orig_idx in enumerate([541, 623, 0, 100]):
            row_df = df[TRANSACTION_FEATURE_ORDER].iloc[[orig_idx]]
            s_bal = predict_transaction(exp["balanced_model"], row_df, "balanced_lr", "Balanced", threshold=thr)
            s_base = predict_transaction(exp["baseline_model"], row_df, "baseline_lr", "Standard", threshold=thr)
            b_row = thr_batch["results_df"].iloc[row_pos]
            assert int(b_row["Balanced_Class"]) == s_bal["predicted_class"]
            assert int(b_row["Standard_Class"]) == s_base["predicted_class"]
            assert np.isclose(b_row["Balanced_Fraud_Prob"], s_bal["fraud_probability"], atol=1e-6)
            assert np.isclose(b_row["Standard_Fraud_Prob"], s_base["fraud_probability"], atol=1e-6)

    print("  [PASS] Batch validation, Class isolation, invalid-row skipping, and dual-model scoring parity verified.")


def test_explainability_and_coefficients():
    print("\n--- Test 3: Explainable AI & Global Coefficients ---")
    df = load_dataset()
    exp = run_experiment(df)

    coef_df = get_model_coefficients(exp["balanced_model"])
    assert len(coef_df) == 30
    assert set(coef_df["Feature"]) == set(TRANSACTION_FEATURE_ORDER)

    for idx in (0, 541, 623):
        row_df = df[TRANSACTION_FEATURE_ORDER].iloc[[idx]]
        for m_key in ("baseline_model", "balanced_model"):
            pipe = exp[m_key]
            pred = predict_transaction(pipe, row_df, m_key, m_key)
            expl = explain_transaction_prediction(pipe, row_df, top_k=6)
            dec_val = float(pipe.decision_function(row_df)[0])
            assert np.isclose(expl["logit"], dec_val, atol=1e-9)
            prob_from_logit = 1.0 / (1.0 + np.exp(-expl["logit"]))
            assert np.isclose(prob_from_logit, pred["fraud_probability"], atol=1e-9)
    print("  [PASS] Global coefficients and exact local log-odds explanations verified against decision_function.")


def test_sqlite_history_persistence():
    print("\n--- Test 4: SQLite Analysis History CRUD ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_history.db"
        init_db(db_file)

        id1 = save_analysis_record(
            transaction_amount=0.0,
            model_used="Balanced Logistic Regression",
            model_key="balanced_lr",
            predicted_class=1,
            prediction_label="Fraud",
            fraud_probability=0.9999,
            threshold=0.50,
            source_label="Dataset Row #541",
            alt_model_label="Standard Logistic Regression",
            alt_prediction_label="Legitimate",
            alt_fraud_probability=0.3477,
            top_factors=[{"feature": "V14", "contribution": 2.41, "direction": "fraud"}],
            db_path=db_file,
        )
        id2 = save_analysis_record(
            transaction_amount=149.62,
            model_used="Balanced Logistic Regression",
            model_key="balanced_lr",
            predicted_class=0,
            prediction_label="Legitimate",
            fraud_probability=0.2134,
            threshold=0.50,
            source_label="Dataset Row #0",
            db_path=db_file,
        )

        all_recs = list_analysis_records(db_path=db_file)
        assert len(all_recs) == 2

        fraud_recs = list_analysis_records(prediction_filter="Fraud", db_path=db_file)
        assert len(fraud_recs) == 1 and fraud_recs[0]["analysis_id"] == id1

        search_recs = list_analysis_records(search_query="Row #0", db_path=db_file)
        assert len(search_recs) == 1 and search_recs[0]["analysis_id"] == id2

        detail = get_analysis_record(id1, db_path=db_file)
        assert detail is not None and detail["top_factors"][0]["feature"] == "V14"

        summary = get_history_summary(db_path=db_file)
        assert summary["total_analyzed"] == 2
        assert summary["fraud_count"] == 1
        assert summary["legit_count"] == 1

        cleared = clear_analysis_history(db_path=db_file)
        assert cleared == 2
        assert get_history_summary(db_path=db_file)["total_analyzed"] == 0
    print("  [PASS] SQLite persistence, search, filtering, details, summary, and clearing verified.")


def test_streamlit_v2_pages_and_simulator():
    print("\n--- Test 5: Streamlit AppTest End-to-End Across All 6 Pages ---")
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception, f"Overview raised exception: {at.exception}"

    # Navigate across all 6 pages
    for btn_key, page_name in [
        ("nav_btn_explorer", "Dataset Explorer"),
        ("nav_btn_model", "Model Comparison"),
        ("nav_btn_test", "Test a Transaction"),
        ("nav_btn_batch", "Batch Scanner"),
        ("nav_btn_help", "Help"),
    ]:
        at.button(key=btn_key).click().run()
        assert not at.exception, f"{page_name} raised exception: {at.exception}"

    # Test Threshold Simulator slider inside Model Comparison
    at.button(key="nav_btn_model").click().run()
    assert not at.exception
    at.slider(key="sim_threshold").set_value(0.25).run()
    assert not at.exception
    model_html = "\n".join(m.value for m in at.main.markdown)
    assert "Threshold 0.25" in model_html

    # Test Threshold slider inside Test a Transaction
    at.button(key="nav_btn_test").click().run()
    assert not at.exception
    at.slider(key="tx_threshold").set_value(0.80).run()
    assert not at.exception
    tx_html = "\n".join(m.value for m in at.main.markdown)
    assert "Threshold: <span class='mono'>0.80</span>" in tx_html or "0.80" in tx_html

    print("  [PASS] All 6 pages, Threshold Simulator, and Analyzer controls verified in AppTest!")


if __name__ == "__main__":
    test_threshold_simulator()
    test_batch_csv_validation_and_scoring()
    test_explainability_and_coefficients()
    test_sqlite_history_persistence()
    test_streamlit_v2_pages_and_simulator()
    print("\n[SUCCESS] ALL FRAUDLENS FEATURE TESTS PASSED!")
