"""
ml/evaluation/metrics.py
========================
Exposes held-out evaluation metrics, PR/ROC curve sampling for Recharts,
threshold simulation, and local/global model explainability from model.py.
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from model import (
    compute_threshold_sweep,
    evaluate_at_threshold,
    explain_transaction_prediction,
    get_model_coefficients,
    predict_batch_transactions,
    predict_transaction,
    run_experiment,
)


def build_curves_payload(
    y_true: Any,
    y_proba_base: np.ndarray,
    y_proba_bal: np.ndarray,
    max_points: int = 110,
) -> Dict[str, Any]:
    """
    Computes Precision-Recall and ROC curve points for both models, sampled cleanly
    for responsive interactive rendering in Recharts.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)

    p_base, r_base, _ = precision_recall_curve(y_arr, y_proba_base)
    p_bal, r_bal, _ = precision_recall_curve(y_arr, y_proba_bal)

    fpr_base, tpr_base, _ = roc_curve(y_arr, y_proba_base)
    fpr_bal, tpr_bal, _ = roc_curve(y_arr, y_proba_bal)

    # Interpolate onto uniform recall/FPR grid so Recharts can render both models cleanly on shared X axis
    grid = np.linspace(0.0, 1.0, max_points)

    # precision_recall_curve returns recall descending; sort ascending for np.interp
    r_base_asc = r_base[::-1]
    p_base_asc = p_base[::-1]
    r_bal_asc = r_bal[::-1]
    p_bal_asc = p_bal[::-1]

    pr_base_interp = np.interp(grid, r_base_asc, p_base_asc)
    pr_bal_interp = np.interp(grid, r_bal_asc, p_bal_asc)

    roc_base_interp = np.interp(grid, fpr_base, tpr_base)
    roc_bal_interp = np.interp(grid, fpr_bal, tpr_bal)

    pr_curve = [
        {
            "recall": round(float(g), 4),
            "standard_precision": round(float(pb), 4),
            "balanced_precision": round(float(pbal), 4),
        }
        for g, pb, pbal in zip(grid, pr_base_interp, pr_bal_interp)
    ]

    roc_curve_pts = [
        {
            "fpr": round(float(g), 4),
            "standard_tpr": round(float(rb), 4),
            "balanced_tpr": round(float(rbal), 4),
            "random_tpr": round(float(g), 4),
        }
        for g, rb, rbal in zip(grid, roc_base_interp, roc_bal_interp)
    ]

    return {
        "pr_curve": pr_curve,
        "roc_curve": roc_curve_pts,
        "baseline_prevalence": round(float(np.mean(y_arr)), 6),
    }


def serialize_model_metrics(res: Dict[str, Any], model_key: str) -> Dict[str, Any]:
    """Extracts JSON-serializable held-out scalar metrics and confusion counts."""
    return {
        "model_key": model_key,
        "model_name": res["model_name"],
        "accuracy": round(float(res["accuracy"]), 6),
        "precision": round(float(res["precision"]), 6),
        "recall": round(float(res["recall"]), 6),
        "f1_score": round(float(res["f1_score"]), 6),
        "pr_auc": round(float(res["pr_auc"]), 6),
        "roc_auc": round(float(res["roc_auc"]), 6),
        "tp": int(res["tp"]),
        "fp": int(res["fp"]),
        "fn": int(res["fn"]),
        "tn": int(res["tn"]),
    }
