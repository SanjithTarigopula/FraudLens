"""
backend/app/services/ml_service.py
==================================
Core ML service bridging FastAPI routes to the authoritative FraudLens
preprocessing, scikit-learn pipelines, evaluation curves, explainability,
threshold simulation, and batch CSV scoring.
"""

import gc
import io
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database.repository import init_db, save_analysis_record  # noqa: E402
from app.models.registry import MODEL_METADATA  # noqa: E402
from data_utils import ensure_dataset_file  # noqa: E402
from ml.artifacts.store import load_or_build_ml_bundle  # noqa: E402
from ml.evaluation.metrics import (  # noqa: E402
    build_curves_payload,
    compute_threshold_sweep,
    evaluate_at_threshold,
    explain_transaction_prediction,
    get_model_coefficients,
    predict_batch_transactions,
    predict_transaction,
    serialize_model_metrics,
)
from ml.preprocessing.dataset_store import DatasetStore  # noqa: E402
from ml.preprocessing.pipeline import (  # noqa: E402
    FEATURE_DESCRIPTIONS,
    TRANSACTION_FEATURE_ORDER,
    validate_and_build_transaction_df,
)


PRESET_SCENARIOS: List[Dict[str, Any]] = [
    {"id": "fraud_541", "label": "Verified Fraud #541", "row_index": 541, "amount": 0.00, "time": 406, "tag": "Fraud"},
    {"id": "fraud_623", "label": "Verified Fraud #623", "row_index": 623, "amount": 529.00, "time": 472, "tag": "Fraud"},
    {"id": "fraud_4920", "label": "Verified Fraud #4920", "row_index": 4920, "amount": 239.93, "time": 4462, "tag": "Fraud"},
    {"id": "legit_0", "label": "Verified Legitimate #0", "row_index": 0, "amount": 149.62, "time": 0, "tag": "Legitimate"},
    {"id": "legit_100", "label": "Verified Legitimate #100", "row_index": 100, "amount": 4.99, "time": 68, "tag": "Legitimate"},
    {"id": "legit_1000", "label": "Verified Legitimate #1000", "row_index": 1000, "amount": 1.00, "time": 755, "tag": "Legitimate"},
]


class FraudLensMLService:
    """Loads compact dataset metadata, byte-offset index, and cached ML pipelines."""

    def __init__(self) -> None:
        init_db()
        self.dataset_path: Path = ensure_dataset_file()
        self.dataset_store: DatasetStore = DatasetStore.load_or_build(self.dataset_path)
        self.summary: Dict[str, Any] = self.dataset_store.summary
        self.amount_payload: Dict[str, Any] = self.dataset_store.amount_distribution
        # Load cached joblib bundle directly without reloading the full CSV into memory
        self.bundle: Dict[str, Any] = load_or_build_ml_bundle()
        self.curves_payload: Dict[str, Any] = build_curves_payload(
            self.bundle["y_test"],
            self.bundle["results_baseline"]["y_proba"],
            self.bundle["results_balanced"]["y_proba"],
        )
        gc.collect()

    def _pipeline_for(self, model_key: str):
        if model_key == "balanced_lr":
            return self.bundle["balanced_model"]
        if model_key == "baseline_lr":
            return self.bundle["baseline_model"]
        raise ValueError(f"Unsupported model_key '{model_key}'. Choose 'balanced_lr' or 'baseline_lr'.")

    def health_status(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "FraudLens FastAPI Backend",
            "dataset_loaded": True,
            "total_transactions": int(self.summary["total_rows"]),
            "models_loaded": ["balanced_lr", "baseline_lr"],
            "feature_count": len(TRANSACTION_FEATURE_ORDER),
            "held_out_test_size": int(len(self.bundle["y_test"])),
        }

    def get_dataset_stats(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "feature_order": list(TRANSACTION_FEATURE_ORDER),
            "feature_descriptions": FEATURE_DESCRIPTIONS,
            "amount_distribution": self.amount_payload,
        }

    def get_dataset_preview(self, class_filter: str = "all", limit: int = 25) -> Dict[str, Any]:
        rows = self.dataset_store.get_preview_rows(class_filter=class_filter, limit=limit)
        return {"filter": class_filter, "count": len(rows), "rows": rows}

    def get_sample_transaction(self, row_index: int) -> Dict[str, Any]:
        return self.dataset_store.get_sample_transaction(row_index)

    def get_presets(self) -> List[Dict[str, Any]]:
        return PRESET_SCENARIOS

    def _resolve_ground_truth(
        self, validated_df: pd.DataFrame, row_index: Optional[int], source_label: Optional[str]
    ) -> Dict[str, Any]:
        if row_index is not None and 0 <= int(row_index) < self.dataset_store.total_rows:
            idx = int(row_index)
            orig_feats, gt = self.dataset_store.read_row_and_class(idx)
            orig = np.array([orig_feats[col] for col in TRANSACTION_FEATURE_ORDER], dtype=np.float64)
            curr = validated_df[TRANSACTION_FEATURE_ORDER].iloc[0].to_numpy(dtype=np.float64)
            if np.allclose(orig, curr, rtol=1e-9, atol=1e-9):
                return {
                    "row_index": idx,
                    "source_label": source_label or f"Dataset Row #{idx:,}",
                    "ground_truth": gt,
                    "ground_truth_label": "Fraud" if gt == 1 else "Legitimate",
                }
        return {
            "row_index": None,
            "source_label": source_label or "Custom Input",
            "ground_truth": None,
            "ground_truth_label": None,
        }

    def predict_single(
        self,
        features: Dict[str, Any],
        model_key: str = "balanced_lr",
        threshold: float = 0.50,
        row_index: Optional[int] = None,
        source_label: Optional[str] = None,
        save_to_history: bool = False,
    ) -> Dict[str, Any]:
        validated_df = validate_and_build_transaction_df(features)
        pipe = self._pipeline_for(model_key)
        meta = MODEL_METADATA[model_key]

        pred = predict_transaction(
            model_pipeline=pipe,
            transaction_input=validated_df,
            model_key=model_key,
            model_label=meta["label"],
            threshold=threshold,
        )
        gt_info = self._resolve_ground_truth(validated_df, row_index, source_label)

        analysis_id = None
        if save_to_history:
            expl = explain_transaction_prediction(pipe, validated_df, top_k=5)
            analysis_id = save_analysis_record(
                transaction_amount=float(validated_df["Amount"].iloc[0]),
                model_used=meta["label"],
                model_key=model_key,
                predicted_class=pred["predicted_class"],
                prediction_label=pred["prediction_label"],
                fraud_probability=float(pred["fraud_probability"] or 0.0),
                threshold=float(threshold),
                source_label=gt_info["source_label"],
                top_factors=expl["top_contributors"],
            )

        return {
            "model_key": pred["model_key"],
            "model_label": pred["model_label"],
            "predicted_class": pred["predicted_class"],
            "prediction_label": pred["prediction_label"],
            "fraud_probability": pred["fraud_probability"],
            "legitimate_probability": pred["legitimate_probability"],
            "decision_threshold": pred["decision_threshold"],
            "transaction_amount": float(validated_df["Amount"].iloc[0]),
            "transaction_time": float(validated_df["Time"].iloc[0]),
            "audit": gt_info,
            "analysis_id": analysis_id,
        }

    def predict_both(
        self,
        features: Dict[str, Any],
        model_key: str = "balanced_lr",
        threshold: float = 0.50,
        row_index: Optional[int] = None,
        source_label: Optional[str] = None,
        save_to_history: bool = False,
    ) -> Dict[str, Any]:
        validated_df = validate_and_build_transaction_df(features)
        gt_info = self._resolve_ground_truth(validated_df, row_index, source_label)

        preds = {}
        for m_key, m_meta in MODEL_METADATA.items():
            p = predict_transaction(
                model_pipeline=self._pipeline_for(m_key),
                transaction_input=validated_df,
                model_key=m_key,
                model_label=m_meta["label"],
                threshold=threshold,
            )
            preds[m_key] = {
                "model_key": p["model_key"],
                "model_label": p["model_label"],
                "predicted_class": p["predicted_class"],
                "prediction_label": p["prediction_label"],
                "fraud_probability": p["fraud_probability"],
                "legitimate_probability": p["legitimate_probability"],
                "decision_threshold": p["decision_threshold"],
            }

        primary = preds[model_key]
        alt_key = "baseline_lr" if model_key == "balanced_lr" else "balanced_lr"
        alt = preds[alt_key]

        expl = explain_transaction_prediction(
            model_pipeline=self._pipeline_for(model_key),
            transaction_input=validated_df,
            top_k=8,
        )

        analysis_id = None
        if save_to_history:
            analysis_id = save_analysis_record(
                transaction_amount=float(validated_df["Amount"].iloc[0]),
                model_used=primary["model_label"],
                model_key=model_key,
                predicted_class=primary["predicted_class"],
                prediction_label=primary["prediction_label"],
                fraud_probability=float(primary["fraud_probability"] or 0.0),
                threshold=float(threshold),
                source_label=gt_info["source_label"],
                alt_model_label=alt["model_label"],
                alt_prediction_label=alt["prediction_label"],
                alt_fraud_probability=float(alt["fraud_probability"] or 0.0),
                top_factors=expl["top_contributors"],
            )

        return {
            "primary_model_key": model_key,
            "threshold": float(threshold),
            "transaction_amount": float(validated_df["Amount"].iloc[0]),
            "transaction_time": float(validated_df["Time"].iloc[0]),
            "primary_prediction": primary,
            "models": preds,
            "models_agree": primary["predicted_class"] == alt["predicted_class"],
            "audit": gt_info,
            "explanation": {
                "model_key": model_key,
                "model_label": MODEL_METADATA[model_key]["label"],
                "intercept": expl["intercept"],
                "logit": expl["logit"],
                "top_contributors": expl["top_contributors"],
                "top_fraud_drivers": expl["top_fraud_drivers"],
                "top_legit_drivers": expl["top_legit_drivers"],
                "causation_note": (
                    "Feature contributions show how each standardized input shifted this linear model's "
                    "log-odds score. They reflect statistical model weights, not real-world causation."
                ),
            },
            "analysis_id": analysis_id,
        }

    def explain_transaction(
        self,
        features: Dict[str, Any],
        model_key: str = "balanced_lr",
        top_k: int = 8,
    ) -> Dict[str, Any]:
        validated_df = validate_and_build_transaction_df(features)
        pipe = self._pipeline_for(model_key)
        expl = explain_transaction_prediction(pipe, validated_df, top_k=top_k)
        pred = predict_transaction(pipe, validated_df, model_key, MODEL_METADATA[model_key]["label"])
        coefs_df = get_model_coefficients(pipe)

        return {
            "model_key": model_key,
            "model_label": MODEL_METADATA[model_key]["label"],
            "predicted_class": pred["predicted_class"],
            "prediction_label": pred["prediction_label"],
            "fraud_probability": pred["fraud_probability"],
            "intercept": expl["intercept"],
            "logit": expl["logit"],
            "top_contributors": expl["top_contributors"],
            "all_contributions": expl["all_contributions"],
            "global_coefficients": coefs_df.to_dict(orient="records"),
            "causation_note": (
                "Feature contributions measure statistical log-odds association within the fitted "
                "Logistic Regression pipeline and do not establish real-world causation."
            ),
        }

    def parse_prompt(
        self,
        prompt: str,
        current_features: Optional[Dict[str, Any]] = None,
        model_key: str = "balanced_lr",
    ) -> Dict[str, Any]:
        text = (prompt or "").strip()
        lowered = text.lower()
        resolved_model = model_key
        if any(tok in lowered for tok in ("standard lr", "baseline", "unweighted", "standard model")):
            resolved_model = "baseline_lr"
        elif any(tok in lowered for tok in ("balanced lr", "weighted", "balanced model", "cost-sensitive")):
            resolved_model = "balanced_lr"

        feature_overrides: Dict[str, float] = {}
        for match in re.finditer(
            r"\b(time|amount|v(?:[1-9]|1\d|2[0-8]))\s*(?:=|:|\bis\b|\s)\s*[€$]?\s*(-?\d+(?:\.\d+)?)\b",
            lowered,
        ):
            raw_key, raw_num = match.group(1), match.group(2)
            canon = "Time" if raw_key == "time" else ("Amount" if raw_key == "amount" else raw_key.upper())
            feature_overrides[canon] = float(raw_num)

        if "Amount" not in feature_overrides:
            curr_match = re.search(r"[€$]\s*(\d+(?:\.\d+)?)", text)
            if curr_match:
                feature_overrides["Amount"] = float(curr_match.group(1))

        row_match = re.search(r"(?:row|index|tx|transaction|#)\s*#?\s*(\d+)\b", lowered)
        if not row_match and re.fullmatch(r"\s*#?\s*(\d+)\s*", lowered):
            row_match = re.fullmatch(r"\s*#?\s*(\d+)\s*", lowered)

        if row_match:
            idx = int(row_match.group(1))
            if idx < 0 or idx >= self.dataset_store.total_rows:
                raise ValueError(f"Row index {idx:,} is out of range (0..{self.dataset_store.total_rows - 1:,}).")
            base = self.get_sample_transaction(idx)
            feats = dict(base["features"])
            if feature_overrides:
                feats.update(feature_overrides)
                return {
                    "features": feats,
                    "row_index": None,
                    "source_label": f"Custom (from Row #{idx:,})",
                    "model_key": resolved_model,
                }
            return {
                "features": feats,
                "row_index": idx,
                "source_label": f"Dataset Row #{idx:,}",
                "model_key": resolved_model,
            }

        if feature_overrides:
            if any(tok in lowered for tok in ("zero", "blank", "empty", "new")) or not current_features:
                feats = {col: 0.0 for col in TRANSACTION_FEATURE_ORDER}
            else:
                feats = {}
                for col in TRANSACTION_FEATURE_ORDER:
                    try:
                        val = float(current_features.get(col, 0.0))
                        feats[col] = val if np.isfinite(val) else 0.0
                    except (TypeError, ValueError):
                        feats[col] = 0.0
            feats.update(feature_overrides)
            return {
                "features": feats,
                "row_index": None,
                "source_label": "Custom Prompt Input",
                "model_key": resolved_model,
            }

        if "fraud" in lowered:
            base = self.get_sample_transaction(541)
            return {
                "features": base["features"],
                "row_index": 541,
                "source_label": "Dataset Row #541",
                "model_key": resolved_model,
            }

        if any(tok in lowered for tok in ("legit", "legitimate", "normal", "safe")):
            base = self.get_sample_transaction(0)
            return {
                "features": base["features"],
                "row_index": 0,
                "source_label": "Dataset Row #0",
                "model_key": resolved_model,
            }

        raise ValueError("Could not parse a row index or feature values. Try 'row 541', 'row 623', or 'Amount=2500 Time=406'.")

    def get_model_comparison(self) -> Dict[str, Any]:
        y_test = self.bundle["y_test"]
        res_base = serialize_model_metrics(self.bundle["results_baseline"], "baseline_lr")
        res_bal = serialize_model_metrics(self.bundle["results_balanced"], "balanced_lr")

        coef_bal = get_model_coefficients(self.bundle["balanced_model"]).to_dict(orient="records")
        coef_base = get_model_coefficients(self.bundle["baseline_model"]).to_dict(orient="records")

        return {
            "test_set_size": int(len(y_test)),
            "actual_frauds": int(np.sum(y_test == 1)),
            "actual_legitimate": int(np.sum(y_test == 0)),
            "models": {
                "balanced_lr": {**res_bal, **MODEL_METADATA["balanced_lr"]},
                "baseline_lr": {**res_base, **MODEL_METADATA["baseline_lr"]},
            },
            "curves": self.curves_payload,
            "global_coefficients": {
                "balanced_lr": coef_bal,
                "baseline_lr": coef_base,
            },
        }

    def evaluate_threshold(self, threshold: float) -> Dict[str, Any]:
        if not math.isfinite(threshold) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError("Threshold must be a finite number between 0.0 and 1.0.")
        y_test = self.bundle["y_test"]
        p_base = self.bundle["results_baseline"]["y_proba"]
        p_bal = self.bundle["results_balanced"]["y_proba"]

        m_base = evaluate_at_threshold(y_test, p_base, threshold)
        m_bal = evaluate_at_threshold(y_test, p_bal, threshold)
        sweep = compute_threshold_sweep(
            y_test,
            p_base,
            p_bal,
            thresholds=np.round(np.linspace(0.05, 0.95, 37), 3),
        )

        def _fmt(m: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "threshold": m["threshold"],
                "precision": round(m["precision"], 6),
                "recall": round(m["recall"], 6),
                "f1_score": round(m["f1_score"], 6),
                "accuracy": round(m["accuracy"], 6),
                "fpr": round(m["fpr"], 6),
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
            }

        return {
            "threshold": round(float(threshold), 4),
            "test_set_size": int(len(y_test)),
            "actual_frauds": int(np.sum(y_test == 1)),
            "balanced_lr": _fmt(m_bal),
            "standard_lr": _fmt(m_base),
            "sweep": sweep.to_dict(orient="records"),
        }

    def score_batch_csv(self, csv_bytes: bytes, threshold: float = 0.50) -> Dict[str, Any]:
        if not math.isfinite(threshold) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError("Threshold must be a finite number between 0.0 and 1.0.")
        if not csv_bytes:
            raise ValueError("Uploaded CSV file is empty.")

        expected = list(TRANSACTION_FEATURE_ORDER)
        total_uploaded_rows = 0
        valid_transactions = 0
        invalid_row_indices: List[int] = []
        balanced_fraud_count = 0
        standard_fraud_count = 0
        has_class_col = False
        class_column_isolated = True
        all_records: List[Dict[str, Any]] = []
        saw_header = False

        try:
            reader = pd.read_csv(io.BytesIO(csv_bytes), chunksize=5000, low_memory=True)
            for raw_chunk in reader:
                if not saw_header:
                    saw_header = True
                    if len(raw_chunk.columns) > 200:
                        raise ValueError("CSV contains too many columns (maximum 200 columns supported).")
                    missing_cols = [col for col in expected if col not in raw_chunk.columns]
                    if missing_cols:
                        preview = ", ".join(missing_cols[:8])
                        suffix = f" (+{len(missing_cols) - 8} more)" if len(missing_cols) > 8 else ""
                        raise ValueError(
                            f"Incompatible CSV schema: missing {len(missing_cols)} required column(s): {preview}{suffix}. "
                            f"Expected 30 feature columns: Time, V1 through V28, and Amount."
                        )
                    has_class_col = "Class" in raw_chunk.columns
                    if raw_chunk.empty:
                        raise ValueError("Uploaded CSV file contains 0 rows.")

                chunk_len = len(raw_chunk)
                if total_uploaded_rows + chunk_len > 100_000:
                    raise ValueError("CSV exceeds maximum batch size of 100,000 rows per upload.")

                work_df = raw_chunk[expected].copy()
                for col in expected:
                    if work_df[col].dtype == bool:
                        work_df[col] = np.nan
                    else:
                        work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

                finite_mask = np.isfinite(work_df.to_numpy(dtype=np.float64)).all(axis=1)
                non_neg_mask = (work_df["Time"] >= 0.0) & (work_df["Amount"] >= 0.0)
                valid_mask = pd.Series(finite_mask, index=work_df.index) & non_neg_mask

                chunk_invalid = [int(i) for i in work_df.index[~valid_mask].tolist()]
                if len(invalid_row_indices) < 25 and chunk_invalid:
                    invalid_row_indices.extend(chunk_invalid[: 25 - len(invalid_row_indices)])

                valid_features = work_df.loc[valid_mask].astype(np.float64)
                if not valid_features.empty:
                    isolated_chunk_class: Optional[pd.Series] = None
                    if has_class_col and class_column_isolated:
                        cls_coerced = pd.to_numeric(raw_chunk.loc[valid_mask, "Class"], errors="coerce")
                        if cls_coerced.isin([0, 1]).all():
                            isolated_chunk_class = cls_coerced.astype(np.int64)
                        else:
                            class_column_isolated = False
                            for rec in all_records:
                                rec.pop("Isolated_Ground_Truth", None)

                    batch_out = predict_batch_transactions(
                        features_df=valid_features,
                        baseline_pipeline=self.bundle["baseline_model"],
                        balanced_pipeline=self.bundle["balanced_model"],
                        threshold=threshold,
                        isolated_class=isolated_chunk_class,
                    )
                    valid_transactions += batch_out["total_transactions"]
                    balanced_fraud_count += batch_out["balanced_fraud_count"]
                    standard_fraud_count += batch_out["standard_fraud_count"]
                    all_records.extend(batch_out["results_df"].to_dict(orient="records"))
                    del batch_out

                total_uploaded_rows += chunk_len
                del raw_chunk, work_df, valid_features
        except UnicodeDecodeError:
            raise ValueError("Uploaded file is not valid UTF-8 CSV text.")
        except pd.errors.EmptyDataError:
            raise ValueError("Uploaded CSV file contains no data.")
        except ValueError:
            raise
        except Exception as err:
            raise ValueError(f"Unable to parse CSV file: {err}")

        if not saw_header or total_uploaded_rows == 0:
            raise ValueError("Uploaded CSV file contains 0 rows.")

        if valid_transactions == 0:
            raise ValueError(
                "No valid transaction rows remain after validation. All rows contain missing, "
                "non-numeric, non-finite, or negative Time/Amount values."
            )

        skipped_rows_count = total_uploaded_rows - valid_transactions
        balanced_legit_count = valid_transactions - balanced_fraud_count
        standard_legit_count = valid_transactions - standard_fraud_count

        return {
            "summary": {
                "total_uploaded_rows": total_uploaded_rows,
                "valid_transactions": valid_transactions,
                "skipped_rows_count": skipped_rows_count,
                "invalid_row_indices": invalid_row_indices[:25],
                "class_column_isolated": bool(has_class_col and class_column_isolated),
                "threshold": float(threshold),
                "balanced_fraud_count": balanced_fraud_count,
                "balanced_legit_count": balanced_legit_count,
                "balanced_fraud_pct": round((balanced_fraud_count / valid_transactions) * 100.0, 2),
                "standard_fraud_count": standard_fraud_count,
                "standard_legit_count": standard_legit_count,
                "standard_fraud_pct": round((standard_fraud_count / valid_transactions) * 100.0, 2),
            },
            "results": all_records,
        }

    def generate_sample_batch_csv(self) -> str:
        return self.dataset_store.generate_sample_batch_csv()


_SERVICE_INSTANCE: Optional[FraudLensMLService] = None


def get_ml_service() -> FraudLensMLService:
    global _SERVICE_INSTANCE
    if _SERVICE_INSTANCE is None:
        _SERVICE_INSTANCE = FraudLensMLService()
    return _SERVICE_INSTANCE
