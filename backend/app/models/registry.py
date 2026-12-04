"""
backend/app/models/registry.py
==============================
Metadata definitions for both authoritative Logistic Regression pipelines.
"""

from typing import Dict, Any

MODEL_METADATA: Dict[str, Dict[str, Any]] = {
    "balanced_lr": {
        "key": "balanced_lr",
        "label": "Balanced Logistic Regression",
        "short_label": "Balanced LR",
        "class_weight": "balanced",
        "algorithm": "LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced', random_state=42)",
        "preprocessing": "StandardScaler fitted strictly on 80% stratified training fold",
        "summary": "Cost-sensitive model penalizing missed frauds inversely proportional to class frequency (~577x).",
    },
    "baseline_lr": {
        "key": "baseline_lr",
        "label": "Standard Logistic Regression",
        "short_label": "Standard LR",
        "class_weight": None,
        "algorithm": "LogisticRegression(solver='lbfgs', max_iter=1000, class_weight=None, random_state=42)",
        "preprocessing": "StandardScaler fitted strictly on 80% stratified training fold",
        "summary": "Unweighted baseline optimizing standard binary cross-entropy across all transactions equally.",
    },
}
