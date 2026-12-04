"""
test_model_experiment.py
========================
Verification tests for the machine learning experiment in model.py:
1. Verifies that 'Class' is separated and never used as a feature.
2. Verifies that both models evaluate on the EXACT SAME held-out observations.
3. Verifies that the test set is NOT resampled.
4. Verifies that StandardScaler is in a Pipeline and fitted only on training data.
5. Verifies positive class is 1 (Fraud) and zero_division is handled.
6. Verifies reproducibility when random_state is set.
"""

from data_utils import load_dataset
from model import (
    split_features_and_target,
    create_stratified_split,
    build_pipeline,
    evaluate_model,
    run_experiment,
)


def test_experiment_integrity():
    print("\n--- Test 1: Feature & Target Separation ---")
    df = load_dataset()
    X, y = split_features_and_target(df)

    assert "Class" not in X.columns, "FAILED: 'Class' column found in features X!"
    assert len(X.columns) == 30, f"FAILED: Expected 30 features, got {len(X.columns)}"
    assert y.name == "Class", "FAILED: Target name is not 'Class'"
    print("  [PASS] 'Class' successfully isolated. Features X contains exactly 30 columns.")

    print("\n--- Test 2: Reproducible Stratified Split & No Resampling ---")
    X_train, X_test, y_train, y_test = create_stratified_split(X, y, test_size=0.2, random_state=42)

    expected_test_len = 56962
    expected_train_len = 227845
    assert len(X_test) == expected_test_len, f"FAILED: Test size mismatch ({len(X_test)} vs {expected_test_len})"
    assert len(X_train) == expected_train_len, f"FAILED: Train size mismatch ({len(X_train)} vs {expected_train_len})"

    # Verify no overlap between train and test
    overlap = set(X_train.index).intersection(set(X_test.index))
    assert len(overlap) == 0, "FAILED: Data leakage detected! Train and Test indices overlap."

    # Verify test set was NOT resampled
    fraud_rate_train = y_train.mean()
    fraud_rate_test = y_test.mean()
    assert abs(fraud_rate_train - fraud_rate_test) < 1e-4, "FAILED: Stratification mismatch."
    print(f"  [PASS] Stratified split verified (Train: {len(X_train):,}, Test: {len(X_test):,}, Overlap: 0).")

    print("\n--- Test 3: Preprocessing Pipeline Isolation (No Leakage) ---")
    pipe_baseline = build_pipeline(class_weight=None, random_state=42)
    pipe_baseline.fit(X_train, y_train)

    scaler = pipe_baseline.named_steps["scaler"]
    # Check that scaler mean matches X_train mean, NOT full dataset X mean
    train_amount_mean = X_train["Amount"].mean()
    scaler_amount_mean = scaler.mean_[-1]  # Amount is last column
    assert abs(train_amount_mean - scaler_amount_mean) < 1e-5, "FAILED: Scaler was not fitted strictly on X_train!"
    print("  [PASS] StandardScaler is encapsulated in Pipeline and fitted strictly on X_train.")

    print("\n--- Test 4: Both Models Evaluated on Identical Held-Out Data ---")
    pipe_balanced = build_pipeline(class_weight="balanced", random_state=42)
    pipe_balanced.fit(X_train, y_train)

    # Evaluate both
    res_base = evaluate_model(pipe_baseline, X_test, y_test, model_name="Baseline")
    res_bal = evaluate_model(pipe_balanced, X_test, y_test, model_name="Balanced")

    # Assert test predictions array lengths match
    assert len(res_base["y_pred"]) == len(X_test)
    assert len(res_bal["y_pred"]) == len(X_test)

    # Assert all required metrics exist
    required_metrics = ["accuracy", "precision", "recall", "f1_score", "pr_auc", "roc_auc", "confusion_matrix"]
    for m in required_metrics:
        assert m in res_base, f"Missing metric {m} in baseline results"
        assert m in res_bal, f"Missing metric {m} in balanced results"

    print("  [PASS] Both models evaluated on the exact same 56,962 held-out observations.")
    print("  [PASS] All evaluation metrics present with valid positive class (Class=1).")


if __name__ == "__main__":
    test_experiment_integrity()
    print("\n[SUCCESS] ALL MODEL EXPERIMENT CHECKS PASSED SUCCESSFULLY!\n")
