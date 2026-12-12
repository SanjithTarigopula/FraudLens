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

import gc
import hashlib
import logging
import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union
import urllib.error
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger("fraudlens.data")

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "creditcard.csv"
EPHEMERAL_DATA_PATH = Path("/tmp/creditcard.csv")

# The 31 required columns in the Kaggle Credit Card Fraud dataset
REQUIRED_PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
REQUIRED_COLUMNS = ["Time"] + REQUIRED_PCA_COLUMNS + ["Amount", "Class"]


def _resolve_default_data_path() -> Path:
    """Resolves dataset path using FRAUDLENS_DATA_PATH, local file, or writable /tmp fallback."""
    configured = os.environ.get("FRAUDLENS_DATA_PATH", "").strip()
    if configured:
        return Path(configured)
    if DEFAULT_DATA_PATH.is_file() and DEFAULT_DATA_PATH.stat().st_size > 0:
        return DEFAULT_DATA_PATH
    return EPHEMERAL_DATA_PATH


def _validate_csv_header_and_chunks(path: Path, chunksize: int = 5000) -> int:
    """Validates CSV readability, non-emptiness, required columns, and binary Class in low-RAM chunks."""
    total_rows = 0
    try:
        reader = pd.read_csv(path, chunksize=chunksize, low_memory=True)
        for chunk in reader:
            if total_rows == 0:
                missing_columns = [col for col in REQUIRED_COLUMNS if col not in chunk.columns]
                if missing_columns:
                    raise ValueError(
                        f"[ERROR] Invalid dataset format! Missing {len(missing_columns)} required column(s):\n"
                        f"  {missing_columns}\n"
                        f"Expected 31 columns: Time, V1 through V28, Amount, and Class."
                    )
            if chunk.empty:
                continue
            unique_labels = set(chunk["Class"].dropna().unique())
            if not unique_labels.issubset({0, 1}):
                invalid_labels = unique_labels - {0, 1}
                raise ValueError(
                    f"[ERROR] Target column 'Class' contains unexpected non-binary labels: {invalid_labels}.\n"
                    f"Expected binary labels: 0 (Legitimate) and 1 (Fraudulent)."
                )
            total_rows += len(chunk)
    except ValueError:
        raise
    except pd.errors.EmptyDataError:
        raise ValueError(f"[ERROR] The CSV file at '{path}' is completely empty.")
    except Exception as e:
        raise ValueError(f"[ERROR] Unable to parse or read CSV file at '{path}'. Details: {e}")

    if total_rows == 0:
        raise ValueError(f"[ERROR] The dataset at '{path}' contains 0 rows.")
    return total_rows


def _read_and_validate_csv(path: Path) -> pd.DataFrame:
    """Reads and validates schema and binary Class labels for a dataset CSV."""
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"[ERROR] The CSV file at '{path}' is completely empty.")
    except Exception as e:
        raise ValueError(f"[ERROR] Unable to parse or read CSV file at '{path}'. Details: {e}")

    if df.empty:
        raise ValueError(f"[ERROR] The dataset at '{path}' contains 0 rows.")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"[ERROR] Invalid dataset format! Missing {len(missing_columns)} required column(s):\n"
            f"  {missing_columns}\n"
            f"Expected 31 columns: Time, V1 through V28, Amount, and Class."
        )

    unique_labels = set(df["Class"].dropna().unique())
    if not unique_labels.issubset({0, 1}):
        invalid_labels = unique_labels - {0, 1}
        raise ValueError(
            f"[ERROR] Target column 'Class' contains unexpected non-binary labels: {invalid_labels}.\n"
            f"Expected binary labels: 0 (Legitimate) and 1 (Fraudulent)."
        )

    return df


def _maybe_download_dataset(target_path: Path) -> bool:
    """
    Fetches and validates creditcard.csv in streaming chunks from FRAUDLENS_DATASET_URL
    when configured and missing locally. Returns True if downloaded, False otherwise.
    """
    url = os.environ.get("FRAUDLENS_DATASET_URL", "").strip()
    if not url:
        return False
    if not url.startswith("https://"):
        raise ValueError("FRAUDLENS_DATASET_URL must use a direct https:// download URL.")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.tmp"
    logger.info("Dataset missing at %s; downloading from FRAUDLENS_DATASET_URL...", target_path)

    req = urllib.request.Request(url, headers={"User-Agent": "FraudLens/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as response, open(tmp_path, "wb") as out_file:
            status = getattr(response, "status", 200)
            if status is not None and int(status) >= 400:
                raise ValueError(f"Dataset download failed with HTTP status {status}.")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise ValueError("Downloaded dataset file is empty.")

        row_count = _validate_csv_header_and_chunks(tmp_path, chunksize=5000)
        tmp_path.replace(target_path)
        gc.collect()
        logger.info("Downloaded and validated dataset (%d rows) at %s.", row_count, target_path)
        return True
    except Exception as exc:
        raise ValueError(
            f"Failed to download a valid FraudLens dataset from FRAUDLENS_DATASET_URL: {exc}"
        ) from exc
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ensure_dataset_file(filepath: Optional[Union[str, Path]] = None) -> Path:
    """
    Resolves dataset path and triggers validated HTTPS download if missing and
    FRAUDLENS_DATASET_URL is configured, without loading the full CSV into memory.
    """
    if filepath is None:
        path = _resolve_default_data_path()
        if not (path.is_file() and path.stat().st_size > 0):
            _maybe_download_dataset(path)
    else:
        path = Path(filepath)

    if not path.is_file():
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at: '{path}'\n\n"
            f"HOW TO RESOLVE:\n"
            f"1. Download 'creditcard.csv' from Kaggle:\n"
            f"   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"2. Place 'creditcard.csv' into: '{path}', OR\n"
            f"3. Set FRAUDLENS_DATASET_URL (direct https:// link) and optionally FRAUDLENS_DATA_PATH.\n"
        )
    return path


def load_dataset(filepath: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Loads and validates the credit card fraud dataset from a CSV file.

    Parameters:
    -----------
    filepath : str or Path, optional
        Path to creditcard.csv. Defaults to FRAUDLENS_DATA_PATH, data/creditcard.csv,
        or /tmp/creditcard.csv when missing locally.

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
    path = ensure_dataset_file(filepath)
    return _read_and_validate_csv(path)


def count_duplicate_rows_chunked(df: pd.DataFrame, chunksize: int = 5000) -> int:
    """
    Counts exact duplicate rows in small chunks using 16-byte blake2b digests over
    canonical row values to avoid Pandas full-table duplicated() memory spikes.
    """
    seen = set()
    duplicate_rows = 0
    n = len(df)
    all_numeric = all(pd.api.types.is_numeric_dtype(dt) for dt in df.dtypes)

    if all_numeric:
        for start in range(0, n, chunksize):
            sub = df.iloc[start : start + chunksize]
            arr = sub.to_numpy(dtype=np.float64, copy=False)
            if not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr)
            if np.any(arr == -0.0) or np.isnan(arr).any():
                arr = arr.copy()
                arr[arr == 0.0] = 0.0
                arr[np.isnan(arr)] = -9.99999999999e123
            raw_bytes = memoryview(arr.data).cast("B")
            stride = arr.shape[1] * 8
            for i in range(arr.shape[0]):
                digest = hashlib.blake2b(
                    raw_bytes[i * stride : (i + 1) * stride],
                    digest_size=16,
                ).digest()
                if digest in seen:
                    duplicate_rows += 1
                else:
                    seen.add(digest)
        del seen
        return duplicate_rows

    for start in range(0, n, chunksize):
        sub = df.iloc[start : start + chunksize]
        row_hashes = pd.util.hash_pandas_object(sub, index=False).to_numpy(dtype=np.uint64)
        for h in row_hashes:
            hv = int(h)
            if hv in seen:
                duplicate_rows += 1
            else:
                seen.add(hv)
    del seen
    return duplicate_rows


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
    duplicate_rows = count_duplicate_rows_chunked(df)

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
