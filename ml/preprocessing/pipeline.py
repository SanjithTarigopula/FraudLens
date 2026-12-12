"""
ml/preprocessing/pipeline.py
============================
Exposes dataset loading, schema validation, and explorer summary computations
by delegating directly to data_utils.py and model.py.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd

from data_utils import (
    DEFAULT_DATA_PATH,
    REQUIRED_COLUMNS,
    REQUIRED_PCA_COLUMNS,
    get_dataset_summary,
    load_dataset,
)
from model import (
    TRANSACTION_FEATURE_ORDER,
    validate_and_build_transaction_df,
    validate_and_prepare_batch_df,
)

FEATURE_DESCRIPTIONS: List[Dict[str, str]] = [
    {
        "name": "Time",
        "type": "float64",
        "description": "Seconds elapsed between this transaction and the first transaction in the 48-hour dataset window.",
    },
    {
        "name": "V1 – V28",
        "type": "float64",
        "description": "28 orthogonal Principal Component Analysis (PCA) features protecting cardholder identity under PCI-DSS.",
    },
    {
        "name": "Amount",
        "type": "float64",
        "description": "Transaction monetary amount in Euros (€).",
    },
    {
        "name": "Class",
        "type": "int64 (Target)",
        "description": "Ground-truth binary target label (0 = Legitimate, 1 = Fraudulent). Strictly excluded from inference.",
    },
]


def compute_amount_payload_from_arrays(
    amounts_legit: np.ndarray,
    amounts_fraud: np.ndarray,
    num_bins: int = 28,
) -> Dict[str, Any]:
    """
    Computes log10(Amount + 1) histogram densities and summary statistics
    directly from 1D NumPy Amount arrays for Legitimate (0) and Fraudulent (1).
    """
    arr_legit = np.asarray(amounts_legit, dtype=np.float64)
    arr_fraud = np.asarray(amounts_fraud, dtype=np.float64)

    log_legit = np.log10(arr_legit + 1.0)
    log_fraud = np.log10(arr_fraud + 1.0)

    max_val = float(max(log_legit.max(), log_fraud.max()))
    bin_edges = np.linspace(0.0, max_val, num_bins + 1)

    legit_hist, _ = np.histogram(log_legit, bins=bin_edges, density=True)
    fraud_hist, _ = np.histogram(log_fraud, bins=bin_edges, density=True)

    bins_payload = []
    for i in range(num_bins):
        mid = float((bin_edges[i] + bin_edges[i + 1]) / 2.0)
        eur_approx = float(max(0.0, (10.0 ** mid) - 1.0))
        bins_payload.append(
            {
                "bin_midpoint": round(mid, 3),
                "approx_eur": round(eur_approx, 2),
                "label": f"€{eur_approx:,.0f}" if eur_approx >= 10 else f"€{eur_approx:.1f}",
                "legitimate_density": round(float(legit_hist[i]), 5),
                "fraud_density": round(float(fraud_hist[i]), 5),
            }
        )

    def _stats(arr: np.ndarray) -> Dict[str, Any]:
        return {
            "count": int(len(arr)),
            "min": round(float(np.min(arr)), 2),
            "q25": round(float(np.quantile(arr, 0.25)), 2),
            "median": round(float(np.median(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "q75": round(float(np.quantile(arr, 0.75)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    return {
        "bins": bins_payload,
        "legitimate_stats": _stats(arr_legit),
        "fraud_stats": _stats(arr_fraud),
    }


def compute_amount_distribution_payload(df: pd.DataFrame, num_bins: int = 28) -> Dict[str, Any]:
    """
    Computes log10(Amount + 1) histogram densities and summary statistics
    separately for Legitimate (Class=0) and Fraudulent (Class=1) records.
    """
    amounts_legit = df.loc[df["Class"] == 0, "Amount"].to_numpy(dtype=np.float64)
    amounts_fraud = df.loc[df["Class"] == 1, "Amount"].to_numpy(dtype=np.float64)
    return compute_amount_payload_from_arrays(amounts_legit, amounts_fraud, num_bins=num_bins)


def get_dataset_preview_rows(
    df: pd.DataFrame,
    class_filter: str = "all",
    limit: int = 25,
) -> List[Dict[str, Any]]:
    """Returns up to `limit` dataset rows filtered by class as JSON-safe dicts."""
    safe_limit = max(1, min(int(limit), 100))
    if class_filter == "legitimate":
        sub = df[df["Class"] == 0].head(safe_limit)
    elif class_filter == "fraud":
        sub = df[df["Class"] == 1].head(safe_limit)
    else:
        sub = df.head(safe_limit)

    records = []
    for idx, row in sub.iterrows():
        item = {"row_index": int(idx)}
        for col in TRANSACTION_FEATURE_ORDER:
            item[col] = round(float(row[col]), 6)
        item["Class"] = int(row["Class"])
        records.append(item)
    return records
