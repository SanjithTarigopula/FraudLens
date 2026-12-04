"""
ml/artifacts/store.py
=====================
Loads or creates the authoritative ML artifact bundle from model.py's
run_experiment() pipeline (StandardScaler + LogisticRegression fitted strictly
on the 80% stratified training fold with random_state=42).
"""

from pathlib import Path
from typing import Any, Dict
import joblib
import pandas as pd

from data_utils import load_dataset
from model import TRANSACTION_FEATURE_ORDER, run_experiment

ARTIFACTS_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ARTIFACTS_DIR / "fraudlens_bundle.joblib"


def load_or_build_ml_bundle(df: pd.DataFrame = None, force_rebuild: bool = False) -> Dict[str, Any]:
    """
    Loads the cached authoritative Pipeline & evaluation bundle if available,
    otherwise runs model.run_experiment(df) and caches it to ml/artifacts/.
    """
    if BUNDLE_PATH.exists() and not force_rebuild:
        bundle = joblib.load(BUNDLE_PATH)
        required_keys = {
            "baseline_model",
            "balanced_model",
            "results_baseline",
            "results_balanced",
            "y_test",
        }
        if required_keys.issubset(bundle.keys()):
            return bundle

    dataset = df if df is not None else load_dataset()
    exp = run_experiment(dataset)

    bundle = {
        "baseline_model": exp["baseline_model"],
        "balanced_model": exp["balanced_model"],
        "results_baseline": {k: v for k, v in exp["results_baseline"].items() if k != "report"},
        "results_balanced": {k: v for k, v in exp["results_balanced"].items() if k != "report"},
        "y_test": exp["y_test"].to_numpy(),
        "feature_order": list(TRANSACTION_FEATURE_ORDER),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    return bundle
