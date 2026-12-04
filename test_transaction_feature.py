"""
test_transaction_feature.py
===========================
Verification script testing the 'Test a Transaction' functionality end-to-end:
1. Verifies that 'Class' is NEVER fed as a prediction input.
2. Verifies exact feature order preservation and input validation.
3. Verifies that selected model controls prediction and probability from the same pipeline.
4. Verifies Streamlit UI state across model switching, input edits, invalid input, and all pages.
"""

import numpy as np
from streamlit.testing.v1 import AppTest

from data_utils import load_dataset
from model import (
    TRANSACTION_FEATURE_ORDER,
    run_experiment,
    validate_and_build_transaction_df,
    predict_transaction,
    explain_transaction_prediction,
)


def test_transaction_inference():
    print("\n--- Testing Single-Transaction Pipeline Inference ---")
    df = load_dataset()
    exp = run_experiment(df)

    pipe_baseline = exp["baseline_model"]
    pipe_balanced = exp["balanced_model"]

    # Test Row 541 (a confirmed fraud case)
    test_idx = 541
    feature_cols = [c for c in df.columns if c != "Class"]
    features_row = df[feature_cols].iloc[[test_idx]]
    ground_truth = int(df["Class"].iloc[test_idx])

    assert "Class" not in features_row.columns, "FAILED: 'Class' was found in input features!"
    assert features_row.shape == (1, 30), f"FAILED: Expected shape (1, 30), got {features_row.shape}"
    assert ground_truth == 1, f"FAILED: Expected row {test_idx} to be fraud (Class=1)"

    res_base = predict_transaction(
        pipe_baseline,
        features_row,
        model_key="baseline_lr",
        model_label="Standard Logistic Regression",
    )
    res_bal = predict_transaction(
        pipe_balanced,
        features_row,
        model_key="balanced_lr",
        model_label="Balanced Logistic Regression",
    )

    assert 0.0 <= res_base["fraud_probability"] <= 1.0
    assert 0.0 <= res_bal["fraud_probability"] <= 1.0
    assert res_base["model_key"] == "baseline_lr"
    assert res_bal["model_key"] == "balanced_lr"
    assert res_base["predicted_class"] == 0 and res_base["prediction_label"] == "Legitimate"
    assert res_bal["predicted_class"] == 1 and res_bal["prediction_label"] == "Fraud"
    assert res_base["input_signature"] != res_bal["input_signature"]

    print(f"  Row #{test_idx} (True Class = {ground_truth}):")
    print(f"    - Baseline LR: {res_base['prediction_label']} ({res_base['fraud_probability']*100:.2f}%)")
    print(f"    - Balanced LR: {res_bal['prediction_label']} ({res_bal['fraud_probability']*100:.2f}%)")

    # Test Row 0 (a confirmed legitimate transaction)
    legit_idx = 0
    legit_features = df[feature_cols].iloc[[legit_idx]]
    legit_ground_truth = int(df["Class"].iloc[legit_idx])
    assert legit_ground_truth == 0

    res_legit_base = predict_transaction(
        pipe_baseline,
        legit_features,
        model_key="baseline_lr",
        model_label="Standard Logistic Regression",
    )
    res_legit_bal = predict_transaction(
        pipe_balanced,
        legit_features,
        model_key="balanced_lr",
        model_label="Balanced Logistic Regression",
    )
    assert res_legit_base["fraud_probability"] != res_legit_bal["fraud_probability"]

    print(f"\n  Row #{legit_idx} (True Class = {legit_ground_truth}):")
    print(f"    - Baseline LR: {res_legit_base['prediction_label']} ({res_legit_base['fraud_probability']*100:.2f}%)")
    print(f"    - Balanced LR: {res_legit_bal['prediction_label']} ({res_legit_bal['fraud_probability']*100:.2f}%)")
    print("\n[PASS] Single transaction prediction and target isolation verified!")


def test_feature_order_and_validation():
    print("\n--- Testing Feature Order Preservation & Input Validation ---")
    df = load_dataset()
    exp = run_experiment(df)

    # Shuffled dict input must be reordered strictly to TRANSACTION_FEATURE_ORDER
    row_dict = df[TRANSACTION_FEATURE_ORDER].iloc[541].to_dict()
    shuffled = {k: row_dict[k] for k in reversed(TRANSACTION_FEATURE_ORDER)}
    validated = validate_and_build_transaction_df(shuffled)
    assert list(validated.columns) == TRANSACTION_FEATURE_ORDER
    assert validated.shape == (1, 30)

    res_direct = predict_transaction(
        exp["balanced_model"],
        df[TRANSACTION_FEATURE_ORDER].iloc[[541]],
        model_key="balanced_lr",
        model_label="Balanced Logistic Regression",
    )
    res_shuffled = predict_transaction(
        exp["balanced_model"],
        shuffled,
        model_key="balanced_lr",
        model_label="Balanced Logistic Regression",
    )
    assert np.isclose(res_direct["fraud_probability"], res_shuffled["fraud_probability"])

    # Invalid cases must raise ValueError
    invalid_cases = [
        {**row_dict, "Class": 1},  # Target leak
        {k: v for k, v in row_dict.items() if k != "Amount"},  # Missing column
        {**row_dict, "Amount": "not-a-number"},  # Non-numeric
        {**row_dict, "V1": ""},  # Empty string
        {**row_dict, "V2": float("nan")},  # NaN
        {**row_dict, "V3": float("inf")},  # Inf
        {**row_dict, "Amount": -5.0},  # Negative Amount
        {**row_dict, "Time": -1.0},  # Negative Time
    ]
    for idx, bad in enumerate(invalid_cases):
        try:
            validate_and_build_transaction_df(bad)
            raise AssertionError(f"Expected ValueError for invalid case #{idx}")
        except ValueError:
            pass

    print("[PASS] Feature order and input validation checks passed!")


def test_explainability_consistency():
    print("\n--- Testing Local Log-Odds Explainability Consistency ---")
    df = load_dataset()
    exp = run_experiment(df)
    row_df = df[TRANSACTION_FEATURE_ORDER].iloc[[541]]

    for m_key in ("baseline_model", "balanced_model"):
        pipe = exp[m_key]
        pred = predict_transaction(pipe, row_df, model_key=m_key, model_label=m_key)
        expl = explain_transaction_prediction(pipe, row_df, top_k=6)

        sigmoid_prob = 1.0 / (1.0 + np.exp(-expl["logit"]))
        assert np.isclose(sigmoid_prob, pred["fraud_probability"], atol=1e-6), (
            f"Explainability logit mismatch for {m_key}: {sigmoid_prob} vs {pred['fraud_probability']}"
        )
        assert len(expl["top_contributors"]) == 6
        assert len(expl["all_contributions"]) == 30

    print("[PASS] Exact additive log-odds explainability matches predict_proba!")


def test_streamlit_model_switching_and_pages():
    print("\n--- Testing Streamlit Model Switching, Input Edits, Validation & All Pages ---")
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception, f"Overview raised exception: {at.exception}"

    # Verify other pages load cleanly via top navigation bar
    for btn_key, page_name in [
        ("nav_btn_explorer", "Dataset Explorer"),
        ("nav_btn_model", "Model Comparison"),
        ("nav_btn_help", "Help"),
    ]:
        at.button(key=btn_key).click().run()
        assert not at.exception, f"{page_name} raised exception: {at.exception}"

    # Test quick scenario navigation from Overview -> Test a Transaction
    at.button(key="nav_btn_overview").click().run()
    assert not at.exception
    at.button(key="pill_fraud_541").click().run()
    assert not at.exception, f"Test a Transaction raised exception: {at.exception}"

    def _main_html():
        return "\n".join(m.value for m in at.main.markdown)

    # 1. Default Balanced LR on Row #541 -> Fraud (100.00%) + Explainability
    html_1 = _main_html()
    assert "FraudLens Analysis Report" in html_1
    assert "Balanced Logistic Regression" in html_1
    assert "Fraud (Class 1)" in html_1
    assert "100.00%" in html_1
    assert "Top Feature Contributions" in html_1

    # 2. Switch to Standard LR -> immediately recalculates!
    at.radio(key="tx_model_key").set_value("baseline_lr").run()
    assert not at.exception
    html_2 = _main_html()
    assert "FraudLens Analysis Report" in html_2
    assert "Standard Logistic Regression" in html_2
    assert "Legitimate (Class 0)" in html_2
    assert "34.77%" in html_2

    # 3. Switch back to Balanced LR -> updates back cleanly
    at.radio(key="tx_model_key").set_value("balanced_lr").run()
    assert not at.exception
    html_3 = _main_html()
    assert "Fraud (Class 1)" in html_3
    assert "100.00%" in html_3

    # 4. Change input Amount -> switches audit to Custom Input and recalculates
    at.text_input(key="tx_field_Amount").set_value("5000.00").run()
    assert not at.exception
    html_4 = _main_html()
    assert "Custom Input" in html_4
    assert "€5,000.00" in html_4

    # 5. Enter invalid input -> shows validation error cleanly without crashing
    at.text_input(key="tx_field_Amount").set_value("invalid_amt").run()
    assert not at.exception
    html_5 = _main_html()
    assert "Invalid Transaction Parameters" in html_5
    assert "FraudLens Analysis Report" not in html_5

    # 6. Test conversational prompt form submission -> load row 623 cleanly
    at.text_input(key="tx_chat_input").set_value("row 623").run()
    at.button(key="FormSubmitter:tx_chat_prompt_form-Analyze").click().run()
    assert not at.exception
    html_6 = _main_html()
    assert "Dataset Row #623" in html_6
    assert "€529.00" in html_6

    # 7. Test navigating back to Overview and then to Dataset Explorer cleanly
    at.button(key="nav_btn_overview").click().run()
    assert not at.exception
    at.button(key="nav_btn_explorer").click().run()
    assert not at.exception

    print("[PASS] Streamlit UI state, model switching, explainability, validation, and all pages verified!")


if __name__ == "__main__":
    test_transaction_inference()
    test_feature_order_and_validation()
    test_explainability_consistency()
    test_streamlit_model_switching_and_pages()
    print("\n[SUCCESS] ALL TRANSACTION FEATURE TESTS PASSED!")
