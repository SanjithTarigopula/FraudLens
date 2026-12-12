"""
test_data_validation.py
=======================
Automated test suite verifying dataset loading, validation rules,
error handling, and statistical summary reporting in data_utils.py.
"""

import io
import os
import tempfile
from pathlib import Path
from unittest import mock
import pandas as pd

from data_utils import (
    load_dataset,
    get_dataset_summary,
    display_dataset_summary,
    DEFAULT_DATA_PATH,
    REQUIRED_COLUMNS,
)


def test_real_dataset_loading_and_integrity():
    """Verifies that the actual creditcard.csv loads with expected dimensions and binary labels."""
    print("\n--- Test 1: Real Dataset Loading and Integrity ---")
    df = load_dataset(str(DEFAULT_DATA_PATH))

    # Assert correct dimensions
    assert len(df) == 284807, f"Expected 284,807 rows, got {len(df)}"
    assert len(df.columns) == 31, f"Expected 31 columns, got {len(df.columns)}"

    # Assert required columns are present
    for col in REQUIRED_COLUMNS:
        assert col in df.columns, f"Missing required column: {col}"

    # Assert binary labels in Class
    unique_labels = set(df["Class"].unique())
    assert unique_labels == {0, 1}, f"Expected Class labels {{0, 1}}, got {unique_labels}"

    print(f"  [PASS] Successfully loaded {len(df):,} rows with all 31 columns and valid binary labels.")


def test_summary_and_fraud_percentage_calculation():
    """Verifies that get_dataset_summary accurately computes stats without altering rows."""
    print("\n--- Test 2: Summary and Fraud Percentage Calculation ---")
    df = load_dataset(str(DEFAULT_DATA_PATH))
    summary = get_dataset_summary(df)

    assert summary["total_rows"] == 284807
    assert summary["total_columns"] == 31
    assert summary["missing_values"] == 0
    assert summary["duplicate_rows"] == 1081
    assert summary["legit_count"] == 284315
    assert summary["fraud_count"] == 492

    # Accurate fraud percentage calculation: 492 / 284807 * 100 = 0.172748...
    expected_pct = (492 / 284807) * 100
    assert abs(summary["fraud_percentage"] - expected_pct) < 1e-5, "Fraud percentage calculation mismatch"

    print("  [PASS] Computed statistics verified:")
    display_dataset_summary(summary)


def test_missing_file_error():
    """Verifies that a clear FileNotFoundError is raised when the CSV is missing."""
    print("\n--- Test 3: Missing File Error Handling ---")
    fake_path = Path("data/non_existent_creditcard.csv")
    try:
        load_dataset(str(fake_path))
        assert False, "Failed: FileNotFoundError was not raised for missing file"
    except FileNotFoundError as err:
        assert "Dataset not found" in str(err)
        assert "Download 'creditcard.csv' from Kaggle" in str(err)
        print("  [PASS] Helpful FileNotFoundError raised successfully.")


def test_missing_columns_error():
    """Verifies that ValueError is raised if any required columns are missing."""
    print("\n--- Test 4: Missing Required Columns Error Handling ---")
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        # Create a malformed CSV missing V1-V28
        bad_df = pd.DataFrame({"Time": [0.0], "Amount": [10.0], "Class": [0]})
        bad_df.to_csv(tmp_path, index=False)

    try:
        try:
            load_dataset(str(tmp_path))
            assert False, "Failed: ValueError was not raised for missing columns"
        except ValueError as err:
            assert "Missing 28 required column(s)" in str(err) or "Invalid dataset format" in str(err)
            print("  [PASS] Helpful ValueError raised for missing columns.")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_invalid_class_labels_error():
    """Verifies that ValueError is raised if Class contains non-binary labels."""
    print("\n--- Test 5: Invalid Class Label Error Handling ---")
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        # Create CSV with all columns, but Class has unexpected value 2
        data = {col: [0.0] for col in REQUIRED_COLUMNS}
        data["Class"] = [2]  # Invalid non-binary label
        pd.DataFrame(data).to_csv(tmp_path, index=False)

    try:
        try:
            load_dataset(str(tmp_path))
            assert False, "Failed: ValueError was not raised for non-binary labels"
        except ValueError as err:
            assert "unexpected non-binary labels" in str(err)
            print("  [PASS] Helpful ValueError raised for non-binary labels.")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_empty_csv_error():
    """Verifies that ValueError is raised for an empty CSV file."""
    print("\n--- Test 6: Empty CSV Error Handling ---")
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        # Create completely empty file

    try:
        try:
            load_dataset(str(tmp_path))
            assert False, "Failed: ValueError was not raised for empty file"
        except ValueError as err:
            assert "completely empty" in str(err) or "contains 0 rows" in str(err)
            print("  [PASS] Helpful ValueError raised for empty CSV file.")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_remote_dataset_download_and_caching():
    """Verifies FRAUDLENS_DATASET_URL validation, download-before-save check, and caching."""
    print("\n--- Test 7: FRAUDLENS_DATASET_URL Download, Validation & Skip-If-Cached ---")
    with tempfile.TemporaryDirectory() as tmp_dir:
        target_csv = Path(tmp_dir) / "creditcard.csv"
        prev_data = os.environ.get("FRAUDLENS_DATA_PATH")
        prev_url = os.environ.get("FRAUDLENS_DATASET_URL")
        os.environ["FRAUDLENS_DATA_PATH"] = str(target_csv)
        try:
            # 1. Non-HTTPS URL rejected
            os.environ["FRAUDLENS_DATASET_URL"] = "http://insecure.example.com/creditcard.csv"
            try:
                load_dataset()
                assert False, "Expected ValueError for http:// FRAUDLENS_DATASET_URL"
            except ValueError as err:
                assert "https://" in str(err)

            # 2. Invalid/HTML download rejected BEFORE replacing target_csv
            class FakeResp:
                def __init__(self, payload: bytes):
                    self.status = 200
                    self._bio = io.BytesIO(payload)
                def read(self, n=-1):
                    return self._bio.read(n)
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    return False

            os.environ["FRAUDLENS_DATASET_URL"] = "https://example.com/bad.csv"
            with mock.patch("data_utils.urllib.request.urlopen", return_value=FakeResp(b"<html>bad</html>")):
                try:
                    load_dataset()
                    assert False, "Expected ValueError for invalid HTML dataset response"
                except ValueError:
                    pass
            assert not target_csv.exists(), "Invalid download must never be saved to target path"

            # 3. Valid CSV downloaded, validated, saved, and skipped on second load
            valid_csv_bytes = pd.DataFrame({col: [0.0] if col != "Class" else [0] for col in REQUIRED_COLUMNS}).to_csv(index=False).encode("utf-8")
            os.environ["FRAUDLENS_DATASET_URL"] = "https://example.com/creditcard.csv"
            with mock.patch("data_utils.urllib.request.urlopen", return_value=FakeResp(valid_csv_bytes)) as mocked_open:
                df1 = load_dataset()
                assert len(df1) == 1
                assert target_csv.exists()
                assert mocked_open.call_count == 1

                # Second load must reuse local cached file without downloading again
                df2 = load_dataset()
                assert len(df2) == 1
                assert mocked_open.call_count == 1
            print("  [PASS] FRAUDLENS_DATASET_URL download, schema validation, and restart caching verified.")
        finally:
            if prev_data is None:
                os.environ.pop("FRAUDLENS_DATA_PATH", None)
            else:
                os.environ["FRAUDLENS_DATA_PATH"] = prev_data
            if prev_url is None:
                os.environ.pop("FRAUDLENS_DATASET_URL", None)
            else:
                os.environ["FRAUDLENS_DATASET_URL"] = prev_url


if __name__ == "__main__":
    test_real_dataset_loading_and_integrity()
    test_summary_and_fraud_percentage_calculation()
    test_missing_file_error()
    test_missing_columns_error()
    test_invalid_class_labels_error()
    test_empty_csv_error()
    test_remote_dataset_download_and_caching()
    print("\n[SUCCESS] ALL 7 VALIDATION TESTS PASSED SUCCESSFULLY!")
