"""
data_utils.py
=============
This module handles:
1. Safe dataset loading with beginner-friendly validation and error messages.
2. Dataset schema and binary label integrity verification.
3. Summary metrics calculation (rows, columns, nulls, duplicates, class distribution).
4. Leakage-free train-test preparation (stratified split & RobustScaler).

DESIGN RULES:
- Never silently modify or delete rows.
- Never log or display sensitive transaction records.
- Provide clear, actionable error messages for beginners.
"""

import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "creditcard.csv"

# The 31 required columns in the Kaggle Credit Card Fraud dataset
REQUIRED_PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
REQUIRED_COLUMNS = ["Time"] + REQUIRED_PCA_COLUMNS + ["Amount", "Class"]


def _maybe_download_dataset(target_path: Path) -> None:
    """Optionally fetches creditcard.csv from FRAUDLENS_DATASET_URL if configured."""
    url = os.environ.get("FRAUDLENS_DATASET_URL", "").strip()
    if not url:
        return
    if not url.startswith("https://"):
        raise ValueError("FRAUDLENS_DATASET_URL must use https://.")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".csv.tmp")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(target_path)


def load_dataset(filepath: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Loads and validates the credit card fraud dataset from a CSV file.

    Parameters:
    -----------
    filepath : str or Path, optional
        Path to creditcard.csv. Defaults to FRAUDLENS_DATA_PATH env var or data/creditcard.csv.

    Returns:
    --------
    pd.DataFrame:
        Validated dataset with intact rows and expected columns.

    Raises:
    -------
    FileNotFoundError:
        If the dataset file does not exist at the specified path.
    ValueError:
        If the file is empty, missing required columns, or contains invalid Class labels.
    """
    if filepath is None:
        resolved = os.environ.get("FRAUDLENS_DATA_PATH", "").strip() or str(DEFAULT_DATA_PATH)
        path = Path(resolved)
        if not path.exists():
            _maybe_download_dataset(path)
    else:
        path = Path(filepath)

    # 1. Check if the file exists
    if not path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: '{path}'\n\n"
            f"HOW TO RESOLVE:\n"
            f"1. Download 'creditcard.csv' from Kaggle:\n"
            f"   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"2. Ensure the 'data/' directory exists in the project root.\n"
            f"3. Place 'creditcard.csv' into the folder: '{path}'\n"
        )

    # 2. Read the CSV file safely
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"[ERROR] The CSV file at '{path}' is completely empty.")
    except Exception as e:
        raise ValueError(f"[ERROR] Unable to parse or read CSV file at '{path}'. Details: {e}")

    # 3. Check for empty dataframe
    if df.empty:
        raise ValueError(f"[ERROR] The dataset at '{path}' contains 0 rows.")

    # 4. Check for required columns
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"[ERROR] Invalid dataset format! Missing {len(missing_columns)} required column(s):\n"
            f"  {missing_columns}\n"
            f"Expected 31 columns: Time, V1 through V28, Amount, and Class."
        )

    # 5. Verify that 'Class' contains strictly binary labels (0 and 1)
    unique_labels = set(df["Class"].dropna().unique())
    if not unique_labels.issubset({0, 1}):
        invalid_labels = unique_labels - {0, 1}
        raise ValueError(
            f"[ERROR] Target column 'Class' contains unexpected non-binary labels: {invalid_labels}.\n"
            f"Expected binary labels: 0 (Legitimate) and 1 (Fraudulent)."
        )

    # Note: We do NOT delete or silently alter rows (e.g. dropna or drop_duplicates)
    # in order to maintain data integrity and avoid silent data alteration.
    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculates comprehensive dataset statistics without modifying the data or
    exposing sensitive row content.

    Returns:
    --------
    dict containing:
        - total_rows: int
        - total_columns: int
        - missing_values: int (total null count across all cells)
        - duplicate_rows: int (number of identical rows found)
        - legit_count: int (Class == 0)
        - fraud_count: int (Class == 1)
        - legit_percentage: float
        - fraud_percentage: float (accurately computed)
        - imbalance_ratio: str
    """
    total_rows = len(df)
    total_columns = len(df.columns)
    missing_values = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    counts = df["Class"].value_counts().to_dict()
    legit_count = int(counts.get(0, 0))
    fraud_count = int(counts.get(1, 0))

    legit_percentage = (legit_count / total_rows) * 100 if total_rows > 0 else 0.0
    fraud_percentage = (fraud_count / total_rows) * 100 if total_rows > 0 else 0.0

    ratio_num = round(legit_count / max(1, fraud_count), 2)

    summary = {
        "total_rows": total_rows,
        "total_transactions": total_rows,
        "total_columns": total_columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "legit_count": legit_count,
        "fraud_count": fraud_count,
        "legit_percentage": legit_percentage,
        "fraud_percentage": fraud_percentage,
        "imbalance_ratio": f"1 : {ratio_num}",
    }
    return summary


def display_dataset_summary(summary: Dict[str, Any]):
    """
    Prints a clean, formatted statistical summary of the dataset to stdout.
    Adheres to privacy by only displaying aggregated metadata.
    """
    print("\n" + "=" * 45)
    print("      FRAUDLENS DATASET VALIDATION REPORT    ")
    print("=" * 45)
    print(f"Total Rows:            {summary['total_rows']:,}")
    print(f"Total Columns:         {summary['total_columns']}")
    print(f"Missing Values (Null): {summary['missing_values']:,}")
    print(f"Duplicate Rows:        {summary['duplicate_rows']:,}")
    print("-" * 45)
    print("Class Distribution:")
    print(f"  - Legitimate (0):    {summary['legit_count']:,} ({summary['legit_percentage']:.4f}%)")
    print(f"  - Fraudulent (1):    {summary['fraud_count']:,} ({summary['fraud_percentage']:.4f}%)")
    print(f"  - Imbalance Ratio:   {summary['imbalance_ratio']}")
    print("=" * 45 + "\n")


def prepare_train_test_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, RobustScaler]:
    """
    Prepares features and labels for model training using a leak-free pipeline.

    DATA LEAKAGE PREVENTION:
    ------------------------
    1. Stratified Split:
       Ensures identical proportions of rare fraud cases (~0.17%) in both splits.
    2. Scaler Isolation:
       Fits RobustScaler STRICTLY on X_train, then applies .transform() to X_test.

    Returns:
    --------
    X_train_scaled, X_test_scaled, y_train, y_test, fitted_scaler
    """
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Stratified train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit scaler strictly on training set
    scaler = RobustScaler()
    cols_to_scale = ["Time", "Amount"]

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    try:
        dataset = load_dataset()
        stats = get_dataset_summary(dataset)
        display_dataset_summary(stats)
    except (FileNotFoundError, ValueError) as err:
        print(err)
