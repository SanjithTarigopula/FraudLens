"""
backend/app/schemas/fraud.py
============================
Strict Pydantic request and response schemas for FraudLens 2.0 API endpoints.
"""

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class TransactionPredictRequest(BaseModel):
    features: Dict[str, Any] = Field(
        ...,
        description="Mapping of all 30 transaction features: Time, V1..V28, and Amount.",
    )
    model_key: Literal["balanced_lr", "baseline_lr"] = Field(
        default="balanced_lr",
        description="Primary Logistic Regression variant.",
    )
    threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Classification probability cutoff in [0.0, 1.0].",
    )
    row_index: Optional[int] = Field(
        default=None,
        ge=0,
        description="Optional dataset row index if loaded from the dataset for ground-truth audit.",
    )
    source_label: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional human-readable input source descriptor.",
    )
    save_to_history: bool = Field(
        default=False,
        description="Whether to persist this analysis run to SQLite history.",
    )

    @field_validator("threshold")
    @classmethod
    def check_finite_threshold(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Classification threshold must be a finite number.")
        return v


class ExplainRequest(BaseModel):
    features: Dict[str, Any]
    model_key: Literal["balanced_lr", "baseline_lr"] = "balanced_lr"
    top_k: int = Field(default=8, ge=1, le=30)


class PromptParseRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500)
    current_features: Optional[Dict[str, Any]] = None
    model_key: Literal["balanced_lr", "baseline_lr"] = "balanced_lr"


# -------------------------------------------------------------------------
# Response Schemas
# -------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    service: str
    dataset_loaded: bool
    total_transactions: int
    models_loaded: List[str]
    feature_count: int
    held_out_test_size: int


class DatasetSummarySchema(BaseModel):
    total_rows: int
    total_transactions: int
    total_columns: int
    missing_values: int
    duplicate_rows: int
    legit_count: int
    fraud_count: int
    legit_percentage: float
    fraud_percentage: float
    imbalance_ratio: str


class FeatureDescriptionSchema(BaseModel):
    name: str
    type: str
    description: str


class AmountStatsGroup(BaseModel):
    count: int
    min: float
    q25: float
    median: float
    mean: float
    q75: float
    max: float


class AmountBinSchema(BaseModel):
    bin_midpoint: float
    approx_eur: float
    label: str
    legitimate_density: float
    fraud_density: float


class AmountDistributionSchema(BaseModel):
    bins: List[AmountBinSchema]
    legitimate_stats: AmountStatsGroup
    fraud_stats: AmountStatsGroup


class DatasetStatsResponse(BaseModel):
    summary: DatasetSummarySchema
    feature_order: List[str]
    feature_descriptions: List[FeatureDescriptionSchema]
    amount_distribution: AmountDistributionSchema


class DatasetPreviewResponse(BaseModel):
    filter: str
    count: int
    rows: List[Dict[str, Any]]


class PresetScenarioSchema(BaseModel):
    id: str
    label: str
    row_index: int
    amount: float
    time: float
    tag: str


class DatasetPresetsResponse(BaseModel):
    presets: List[PresetScenarioSchema]


class SampleTransactionResponse(BaseModel):
    row_index: int
    features: Dict[str, float]
    isolated_ground_truth: int
    isolated_ground_truth_label: str


class AuditInfoSchema(BaseModel):
    row_index: Optional[int]
    source_label: str
    ground_truth: Optional[int]
    ground_truth_label: Optional[str]


class ModelPredictionSchema(BaseModel):
    model_key: str
    model_label: str
    predicted_class: int
    prediction_label: str
    fraud_probability: Optional[float]
    legitimate_probability: Optional[float]
    decision_threshold: Optional[float]


class SinglePredictionResponse(ModelPredictionSchema):
    transaction_amount: float
    transaction_time: float
    audit: AuditInfoSchema
    analysis_id: Optional[str]


class FeatureContributionSchema(BaseModel):
    feature: str
    raw_value: float
    scaled_value: float
    coefficient: float
    contribution: float
    abs_contribution: float
    direction: str


class LocalExplanationSchema(BaseModel):
    model_key: str
    model_label: str
    intercept: float
    logit: float
    top_contributors: List[FeatureContributionSchema]
    top_fraud_drivers: List[FeatureContributionSchema]
    top_legit_drivers: List[FeatureContributionSchema]
    causation_note: str


class ComparePredictionResponse(BaseModel):
    primary_model_key: str
    threshold: float
    transaction_amount: float
    transaction_time: float
    primary_prediction: ModelPredictionSchema
    models: Dict[str, ModelPredictionSchema]
    models_agree: bool
    audit: AuditInfoSchema
    explanation: LocalExplanationSchema
    analysis_id: Optional[str]


class PromptParseResponse(BaseModel):
    features: Dict[str, float]
    row_index: Optional[int]
    source_label: str
    model_key: Literal["balanced_lr", "baseline_lr"]


class GlobalCoefficientSchema(BaseModel):
    Feature: str
    Coefficient: float
    Abs_Weight: float = Field(alias="Abs Weight")
    Direction: str

    model_config = {"populate_by_name": True}


class ExplainResponse(BaseModel):
    model_key: str
    model_label: str
    predicted_class: int
    prediction_label: str
    fraud_probability: Optional[float]
    intercept: float
    logit: float
    top_contributors: List[FeatureContributionSchema]
    all_contributions: List[FeatureContributionSchema]
    global_coefficients: List[Dict[str, Any]]
    causation_note: str


class ModelComparisonItemSchema(BaseModel):
    model_key: str
    model_name: str
    label: str
    short_label: str
    class_weight: Optional[str]
    algorithm: str
    preprocessing: str
    summary: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    pr_auc: float
    roc_auc: float
    tp: int
    fp: int
    fn: int
    tn: int


class CurvesPayloadSchema(BaseModel):
    pr_curve: List[Dict[str, float]]
    roc_curve: List[Dict[str, float]]
    baseline_prevalence: float


class ModelMetricsResponse(BaseModel):
    test_set_size: int
    actual_frauds: int
    actual_legitimate: int
    models: Dict[str, ModelComparisonItemSchema]
    curves: CurvesPayloadSchema
    global_coefficients: Dict[str, List[Dict[str, Any]]]


class ThresholdMetricsSchema(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    fpr: float
    tp: int
    fp: int
    fn: int
    tn: int


class ThresholdEvaluateResponse(BaseModel):
    threshold: float
    test_set_size: int
    actual_frauds: int
    balanced_lr: ThresholdMetricsSchema
    standard_lr: ThresholdMetricsSchema
    sweep: List[Dict[str, float]]


class BatchSummarySchema(BaseModel):
    total_uploaded_rows: int
    valid_transactions: int
    skipped_rows_count: int
    invalid_row_indices: List[int]
    class_column_isolated: bool
    threshold: float
    balanced_fraud_count: int
    balanced_legit_count: int
    balanced_fraud_pct: float
    standard_fraud_count: int
    standard_legit_count: int
    standard_fraud_pct: float


class BatchPredictResponse(BaseModel):
    summary: BatchSummarySchema
    results: List[Dict[str, Any]]


class HistoryFactorSchema(BaseModel):
    feature: str
    contribution: float
    direction: str


class HistoryRecordResponse(BaseModel):
    analysis_id: str
    timestamp: str
    source_label: str
    transaction_amount: float
    model_used: str
    model_key: str
    predicted_class: int
    prediction_label: str
    fraud_probability: float
    threshold: float
    alt_model_label: Optional[str] = None
    alt_prediction_label: Optional[str] = None
    alt_fraud_probability: Optional[float] = None
    top_factors: List[HistoryFactorSchema] = []


class HistorySummaryResponse(BaseModel):
    total_analyzed: int
    fraud_count: int
    legit_count: int
    fraud_rate_pct: float
    avg_fraud_prob: float
    recent_records: List[HistoryRecordResponse]
    trend_records: List[Dict[str, Any]]


class HistoryListResponse(BaseModel):
    records: List[HistoryRecordResponse]
    summary: HistorySummaryResponse


class ClearHistoryResponse(BaseModel):
    cleared_count: int
