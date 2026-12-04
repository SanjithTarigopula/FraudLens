"""
model.py
========
FraudLens: Machine Learning Experiment Module.

Research Question:
-------------------
"How does class weighting affect fraud detection performance compared with an
unweighted Logistic Regression baseline on the same held-out data?"

This module:
1. Separates features (X) and target (y = Class).
2. Performs a reproducible, stratified train/test split.
3. Builds scikit-learn Pipelines bundling StandardScaler and LogisticRegression,
   ensuring feature scaling is fitted strictly on training data (no data leakage).
4. Trains:
   - Model A: Standard Logistic Regression (default unweighted baseline).
   - Model B: Balanced Logistic Regression (class_weight='balanced').
5. Evaluates both models on the exact same held-out test data for fair comparison.
6. Computes comprehensive evaluation metrics (Precision, Recall, F1, PR-AUC, ROC-AUC, Confusion Matrix).
7. Formats results in clean, reusable structures for CLI and app.py.
"""

import os
# Ensure writable cache directory for Matplotlib in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

from typing import Dict, Any, Tuple, Sequence, Mapping, Union, Optional, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates the target column 'Class' from input features.

    Parameters:
    -----------
    df : pd.DataFrame
        Complete dataset containing features and target.

    Returns:
    --------
    X (pd.DataFrame): 30 numerical features (Time, V1-V28, Amount).
    y (pd.Series): Binary target labels (0 = Legitimate, 1 = Fraud).

    Raises:
    -------
    KeyError: If 'Class' column is not found in df.
    """
    if "Class" not in df.columns:
        raise KeyError("[ERROR] Target column 'Class' was not found in the dataset.")

    # Guarantee that 'Class' is NEVER used as an input feature
    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].copy()

    return X, y


def create_stratified_split(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits features and labels into training and testing sets with stratification.

    WHY STRATIFICATION IS CRUCIAL:
    ------------------------------
    Because fraud accounts for only ~0.17% of transactions, a naive random split
    could result in an unrepresentative test set. 'stratify=y' guarantees that
    both the training set and the held-out test set contain the exact same
    proportions of legitimate vs. fraudulent records.

    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float
        Proportion of dataset to reserve for test split (default: 0.2 = 20%).
    random_state : int
        Seed for reproducible splitting.

    Returns:
    --------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_pipeline(
    class_weight=None, random_state: int = 42, max_iter: int = 1000
) -> Pipeline:
    """
    Builds a scikit-learn Pipeline combining StandardScaler and LogisticRegression.

    PREVENTING DATA LEAKAGE USING PIPELINES:
    ----------------------------------------
    When we call pipeline.fit(X_train, y_train):
    1. StandardScaler calculates the mean (μ) and standard deviation (σ) ONLY on X_train.
    2. X_train is transformed and passed to Logistic Regression for training.

    When we call pipeline.predict(X_test) or pipeline.predict_proba(X_test):
    1. X_test is standardized using the training μ and σ parameters.
    2. Zero information from the held-out test set ever leaks into the training process!

    Parameters:
    -----------
    class_weight : None or 'balanced'
        - None: Default unweighted baseline where every transaction has weight 1.0.
        - 'balanced': Automatically adjusts weights inversely proportional to class frequencies.
    random_state : int
        Seed for deterministic solver optimization.
    max_iter : int
        Maximum number of iterations for the L-BFGS solver to converge.

    Returns:
    --------
    Pipeline: An un-fitted scikit-learn pipeline.
    """
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight=class_weight,
                    random_state=random_state,
                    max_iter=max_iter,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    return pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> Dict[str, Any]:
    """
    Evaluates a trained Pipeline on the held-out test set.

    METRICS EXPLAINED IN SIMPLE LANGUAGE:
    -------------------------------------
    1. Accuracy:
       - What it measures: Overall percentage of correct predictions.
       - Caution: Highly deceptive on imbalanced data! A dummy model predicting 0 for all
         samples achieves 99.83% accuracy while detecting zero fraud.
    2. Recall (Sensitivity, TP / [TP + FN]):
       - What it measures: What percentage of ACTUAL fraud cases did the model catch?
       - Why it matters: High recall means fewer fraudulent transactions slip through undetected.
    3. Precision (TP / [TP + FP]):
       - What it measures: When the model sounds an alarm for fraud, how often is it right?
       - Why it matters: High precision means fewer legitimate customer transactions are falsely blocked.
    4. F1-Score:
       - What it measures: The harmonic mean of Precision and Recall.
       - Why it matters: Balances false alarms against missed detections.
    5. PR-AUC (Average Precision Score):
       - What it measures: Area under the Precision-Recall curve across all decision thresholds.
       - Why it matters: The gold-standard metric for rare event detection (< 1% prevalence).
    6. ROC-AUC:
       - What it measures: The model's ability to rank a random positive higher than a random negative.
    7. Confusion Matrix:
       - TN: Legitimate correctly approved.
       - FP: Legitimate falsely flagged as fraud (False Alarm).
       - FN: Fraud missed (DANGEROUS financial theft!).
       - TP: Fraud correctly caught.

    Parameters:
    -----------
    pipeline : Pipeline
        Trained scikit-learn Pipeline.
    X_test : pd.DataFrame
        Held-out test features.
    y_test : pd.Series
        Held-out true binary labels.
    model_name : str
        Human-readable name for reporting.

    Returns:
    --------
    dict containing all computed scalar metrics, confusion matrix, and prediction arrays.
    """
    # 1. Generate predictions and predicted probabilities
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # 2. Compute confusion matrix (TN, FP, FN, TP)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # 3. Calculate evaluation metrics with explicit positive class (pos_label=1) and zero_division handling
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    pr_auc = average_precision_score(y_test, y_proba, pos_label=1)
    roc_auc = roc_auc_score(y_test, y_proba)

    # 4. Detailed text classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate (0)", "Fraudulent (1)"],
        digits=4,
        zero_division=0,
    )

    results = {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
        "report": report,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

    return results


def compare_models(
    results_baseline: Dict[str, Any], results_balanced: Dict[str, Any]
) -> pd.DataFrame:
    """
    Creates a clean, side-by-side comparison DataFrame between Baseline and Balanced models.
    """
    data = {
        "Evaluation Metric": [
            "Accuracy",
            "Recall (Fraud Detection Rate)",
            "Precision (Alert Reliability)",
            "F1-Score",
            "PR-AUC (Average Precision)",
            "ROC-AUC",
            "False Negatives (Missed Frauds)",
            "False Positives (False Alarms)",
            "True Positives (Caught Frauds)",
        ],
        "Standard LR (Baseline)": [
            f"{results_baseline['accuracy'] * 100:.2f}%",
            f"{results_baseline['recall'] * 100:.2f}%",
            f"{results_baseline['precision'] * 100:.2f}%",
            f"{results_baseline['f1_score']:.4f}",
            f"{results_baseline['pr_auc']:.4f}",
            f"{results_baseline['roc_auc']:.4f}",
            f"{results_baseline['fn']}",
            f"{results_baseline['fp']}",
            f"{results_baseline['tp']}",
        ],
        "Balanced LR (class_weight='balanced')": [
            f"{results_balanced['accuracy'] * 100:.2f}%",
            f"{results_balanced['recall'] * 100:.2f}%",
            f"{results_balanced['precision'] * 100:.2f}%",
            f"{results_balanced['f1_score']:.4f}",
            f"{results_balanced['pr_auc']:.4f}",
            f"{results_balanced['roc_auc']:.4f}",
            f"{results_balanced['fn']}",
            f"{results_balanced['fp']}",
            f"{results_balanced['tp']}",
        ],
    }
    return pd.DataFrame(data)


def plot_confusion_matrices(
    results_baseline: Dict[str, Any],
    results_balanced: Dict[str, Any],
    dark_theme: bool = True,
) -> plt.Figure:
    """
    Generates a side-by-side Matplotlib/Seaborn heatmap comparison of both confusion matrices
    with a refined minimalist dark SaaS aesthetic.
    """
    fig_bg = "#111114" if dark_theme else "#ffffff"
    text_color = "#F5F5F5" if dark_theme else "#000000"
    muted_color = "#A1A1AA" if dark_theme else "#555555"
    border_color = "#27272A" if dark_theme else "#cccccc"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=fig_bg)

    configs = [
        (
            results_baseline,
            "Standard LR (Baseline)",
            sns.dark_palette("#60A5FA", as_cmap=True) if dark_theme else "Blues",
            "#93C5FD",
        ),
        (
            results_balanced,
            "Balanced LR (class_weight='balanced')",
            sns.dark_palette("#A78BFA", as_cmap=True) if dark_theme else "Purples",
            "#C4B5FD",
        ),
    ]

    for ax, (res, title, cmap, title_accent) in zip(axes, configs):
        ax.set_facecolor(fig_bg)
        cm = res["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap=cmap,
            cbar=False,
            ax=ax,
            linewidths=0.8,
            linecolor=border_color,
            annot_kws={"size": 12, "weight": "bold", "color": text_color},
            xticklabels=["Legitimate (0)", "Fraud (1)"],
            yticklabels=["Legitimate (0)", "Fraud (1)"],
        )
        ax.set_title(
            f"{title}\nRecall: {res['recall']:.2%}  ·  Precision: {res['precision']:.2%}",
            fontsize=10.5,
            fontweight="bold",
            color=title_accent if dark_theme else "#111111",
            pad=12,
        )
        ax.set_xlabel("Predicted Label", fontsize=9.5, fontweight="medium", color=muted_color, labelpad=8)
        ax.set_ylabel("True Label", fontsize=9.5, fontweight="medium", color=muted_color, labelpad=8)
        ax.tick_params(colors=text_color, labelsize=9)

        if dark_theme:
            for spine in ax.spines.values():
                spine.set_color(border_color)
                spine.set_linewidth(0.8)

    plt.tight_layout(pad=1.6)
    return fig


def plot_metrics_comparison_bar_chart(
    results_baseline: Dict[str, Any],
    results_balanced: Dict[str, Any],
    dark_theme: bool = True,
) -> plt.Figure:
    """
    Plots a grouped bar chart comparing Precision, Recall, F1-Score, PR-AUC, and ROC-AUC
    between Standard Logistic Regression and Balanced Logistic Regression.
    """
    fig_bg = "#111114" if dark_theme else "#ffffff"
    text_color = "#F5F5F5" if dark_theme else "#000000"
    muted_color = "#A1A1AA" if dark_theme else "#555555"
    border_color = "#27272A" if dark_theme else "#cccccc"
    grid_color = "#27272A" if dark_theme else "#e0e0e0"

    metrics = ["Precision", "Recall", "F1-Score", "PR-AUC", "ROC-AUC"]
    baseline_scores = [
        results_baseline["precision"],
        results_baseline["recall"],
        results_baseline["f1_score"],
        results_baseline["pr_auc"],
        results_baseline["roc_auc"],
    ]
    balanced_scores = [
        results_balanced["precision"],
        results_balanced["recall"],
        results_balanced["f1_score"],
        results_balanced["pr_auc"],
        results_balanced["roc_auc"],
    ]

    x = np.arange(len(metrics))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.4, 4.4), facecolor=fig_bg)
    ax.set_facecolor(fig_bg)

    rects1 = ax.bar(
        x - width / 2,
        baseline_scores,
        width,
        label="Standard LR (Baseline)",
        color="#60A5FA" if dark_theme else "#1f77b4",
        edgecolor="none",
        alpha=0.9,
    )
    rects2 = ax.bar(
        x + width / 2,
        balanced_scores,
        width,
        label="Balanced LR (class_weight='balanced')",
        color="#A78BFA" if dark_theme else "#d62728",
        edgecolor="none",
        alpha=0.92,
    )

    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=10, fontweight="medium", color=muted_color)
    ax.set_title(
        "Evaluation Metrics Comparison on Held-Out Test Set",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
        color=text_color,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight="medium", color=text_color)
    ax.set_ylim(0, 1.18)
    ax.tick_params(colors=muted_color, labelsize=9)

    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#19191E" if dark_theme else "#ffffff",
        edgecolor=border_color,
        fontsize=9,
    )
    if dark_theme:
        for t in leg.get_texts():
            t.set_color(text_color)

    ax.grid(axis="y", linestyle="--", alpha=0.55, color=grid_color)
    ax.set_axisbelow(True)

    if dark_theme:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(border_color)
        ax.spines["bottom"].set_color(border_color)

    for rect in list(rects1) + list(rects2):
        height = rect.get_height()
        ax.annotate(
            f"{height * 100:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
            color=text_color,
        )

    plt.tight_layout(pad=1.4)
    return fig


def plot_pr_and_roc_curves(
    results_baseline: Dict[str, Any],
    results_balanced: Dict[str, Any],
    y_test: pd.Series,
    dark_theme: bool = True,
) -> plt.Figure:
    """
    Plots Precision-Recall and ROC curves side-by-side for Standard vs Balanced LR.
    """
    fig_bg = "#111114" if dark_theme else "#ffffff"
    text_color = "#F5F5F5" if dark_theme else "#111111"
    muted_color = "#A1A1AA" if dark_theme else "#555555"
    border_color = "#27272A" if dark_theme else "#cccccc"

    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.3), facecolor=fig_bg)

    for ax in (ax_pr, ax_roc):
        ax.set_facecolor(fig_bg)
        ax.grid(True, linestyle="--", alpha=0.5, color=border_color)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted_color, labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(border_color)
        ax.spines["bottom"].set_color(border_color)

    # Precision-Recall Curve
    p_base, r_base, _ = precision_recall_curve(y_test, results_baseline["y_proba"])
    p_bal, r_bal, _ = precision_recall_curve(y_test, results_balanced["y_proba"])
    prevalence = float(np.mean(y_test))

    ax_pr.plot(r_base, p_base, color="#60A5FA", linewidth=2.0, label=f"Standard LR (AP = {results_baseline['pr_auc']:.4f})")
    ax_pr.plot(r_bal, p_bal, color="#A78BFA", linewidth=2.0, label=f"Balanced LR (AP = {results_balanced['pr_auc']:.4f})")
    ax_pr.axhline(prevalence, color="#71717A", linestyle=":", linewidth=1.2, label=f"Baseline Prevalence ({prevalence:.4f})")
    ax_pr.set_title("Precision–Recall Curve", fontsize=11, fontweight="bold", color=text_color, pad=10)
    ax_pr.set_xlabel("Recall (Fraud Catch Rate)", fontsize=9.5, color=muted_color)
    ax_pr.set_ylabel("Precision", fontsize=9.5, color=muted_color)
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.04)
    leg_pr = ax_pr.legend(loc="lower left", frameon=True, facecolor="#19191E", edgecolor=border_color, fontsize=8.5)
    for t in leg_pr.get_texts():
        t.set_color(text_color)

    # ROC Curve
    fpr_base, tpr_base, _ = roc_curve(y_test, results_baseline["y_proba"])
    fpr_bal, tpr_bal, _ = roc_curve(y_test, results_balanced["y_proba"])

    ax_roc.plot(fpr_base, tpr_base, color="#60A5FA", linewidth=2.0, label=f"Standard LR (AUC = {results_baseline['roc_auc']:.4f})")
    ax_roc.plot(fpr_bal, tpr_bal, color="#A78BFA", linewidth=2.0, label=f"Balanced LR (AUC = {results_balanced['roc_auc']:.4f})")
    ax_roc.plot([0, 1], [0, 1], color="#71717A", linestyle=":", linewidth=1.2, label="Random Classifier (0.50)")
    ax_roc.set_title("ROC Curve", fontsize=11, fontweight="bold", color=text_color, pad=10)
    ax_roc.set_xlabel("False Positive Rate", fontsize=9.5, color=muted_color)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=9.5, color=muted_color)
    ax_roc.set_xlim(-0.01, 1.02)
    ax_roc.set_ylim(0.0, 1.04)
    leg_roc = ax_roc.legend(loc="lower right", frameon=True, facecolor="#19191E", edgecolor=border_color, fontsize=8.5)
    for t in leg_roc.get_texts():
        t.set_color(text_color)

    plt.tight_layout(pad=1.5)
    return fig


def run_experiment(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes the complete machine learning experiment addressing the research question:
    'How does class weighting affect fraud detection performance compared with an
    unweighted Logistic Regression baseline on the same held-out data?'

    EXPERIMENT STEPS:
    -----------------
    1. Separate features (X) and target (y).
    2. Create stratified train/test split.
    3. Verify and assert that held-out test data is identical for both models.
    4. Fit unweighted baseline Pipeline on X_train.
    5. Fit balanced Pipeline on X_train.
    6. Evaluate both models on the exact same X_test.
    7. Generate comparative metrics and visual reports.

    Returns:
    --------
    dict containing:
        - 'baseline_model': Fitted baseline Pipeline
        - 'balanced_model': Fitted balanced Pipeline
        - 'results_baseline': Dict of baseline metrics
        - 'results_balanced': Dict of balanced metrics
        - 'comparison_df': pd.DataFrame comparison table
        - 'X_test': Test features dataframe
        - 'y_test': Test target series
    """
    # 1. Feature / target separation
    X, y = split_features_and_target(df)

    # 2. Stratified train/test split
    X_train, X_test, y_train, y_test = create_stratified_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 3. Sanity verification: Ensure exact same held-out data is used
    assert len(X_test) == len(y_test), "Mismatch between X_test and y_test length."
    assert not X_train.index.isin(X_test.index).any(), "Data leakage: Train and Test indices overlap!"

    # 4. Model A: Unweighted Baseline Pipeline
    print("[INFO] Training Model A: Standard Logistic Regression (Unweighted Baseline)...")
    pipe_baseline = build_pipeline(class_weight=None, random_state=random_state)
    pipe_baseline.fit(X_train, y_train)

    # 5. Model B: Balanced Logistic Regression Pipeline
    print("[INFO] Training Model B: Balanced Logistic Regression (class_weight='balanced')...")
    pipe_balanced = build_pipeline(class_weight="balanced", random_state=random_state)
    pipe_balanced.fit(X_train, y_train)

    # 6. Evaluate both models on the IDENTICAL held-out test data
    print("[INFO] Evaluating both models on the same held-out test set...")
    results_baseline = evaluate_model(
        pipe_baseline, X_test, y_test, model_name="Standard Logistic Regression"
    )
    results_balanced = evaluate_model(
        pipe_balanced, X_test, y_test, model_name="Balanced Logistic Regression"
    )

    # 7. Build comparison table
    comparison_df = compare_models(results_baseline, results_balanced)

    experiment_bundle = {
        "baseline_model": pipe_baseline,
        "balanced_model": pipe_balanced,
        "results_baseline": results_baseline,
        "results_balanced": results_balanced,
        "comparison_df": comparison_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }

    return experiment_bundle


TRANSACTION_FEATURE_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def validate_and_build_transaction_df(
    transaction_input: Union[Mapping[str, Any], pd.DataFrame],
    expected_columns: Sequence[str] = TRANSACTION_FEATURE_ORDER,
) -> pd.DataFrame:
    """
    Validates single-transaction inputs and builds a single-row DataFrame
    matching the exact training feature schema and column order.

    Rejects missing fields, booleans, non-numeric strings, NaN/Inf values,
    negative Time/Amount values, or accidental inclusion of target 'Class'.
    """
    expected = list(expected_columns)

    if isinstance(transaction_input, pd.DataFrame):
        if "Class" in transaction_input.columns:
            raise ValueError("Target column 'Class' must not be included as an input feature.")
        if len(transaction_input) != 1:
            raise ValueError(
                f"Expected exactly 1 transaction row, received {len(transaction_input)} rows."
            )
        raw_map: Dict[str, Any] = transaction_input.iloc[0].to_dict()
    elif isinstance(transaction_input, Mapping):
        if "Class" in transaction_input:
            raise ValueError("Target column 'Class' must not be included as an input feature.")
        raw_map = dict(transaction_input)
    else:
        raise ValueError("Transaction input must be a mapping of feature values or a 1-row DataFrame.")

    missing = [col for col in expected if col not in raw_map]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise ValueError(f"Missing required transaction feature(s): {preview}{suffix}.")

    validated_row: Dict[str, float] = {}
    invalid_fields = []
    non_negative_fields = {"Time", "Amount"}

    for col in expected:
        raw_val = raw_map[col]
        if raw_val is None or isinstance(raw_val, bool):
            invalid_fields.append(f"{col} (missing or invalid type)")
            continue
        if isinstance(raw_val, str):
            stripped = raw_val.strip()
            if stripped == "":
                invalid_fields.append(f"{col} (empty)")
                continue
            raw_val = stripped
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            invalid_fields.append(f"{col} (non-numeric)")
            continue
        if not np.isfinite(num_val):
            invalid_fields.append(f"{col} (must be finite)")
            continue
        if col in non_negative_fields and num_val < 0.0:
            invalid_fields.append(f"{col} (must be >= 0)")
            continue
        validated_row[col] = num_val

    if invalid_fields:
        preview = ", ".join(invalid_fields[:5])
        suffix = f" (+{len(invalid_fields) - 5} more)" if len(invalid_fields) > 5 else ""
        raise ValueError(f"Invalid transaction input value(s): {preview}{suffix}.")

    df_row = pd.DataFrame([validated_row], columns=expected, dtype=np.float64)
    return df_row


def predict_transaction(
    model_pipeline: Pipeline,
    transaction_input: Union[Mapping[str, Any], pd.DataFrame],
    model_key: str,
    model_label: str,
    expected_columns: Sequence[str] = TRANSACTION_FEATURE_ORDER,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Runs single-transaction inference using the selected fitted Pipeline.

    Uses the pipeline's own fitted StandardScaler and classifier without fitting
    or double-scaling, ensuring prediction label and probability come from the
    exact same selected model.
    """
    if model_pipeline is None or not hasattr(model_pipeline, "predict"):
        raise ValueError(f"Selected model '{model_label}' is not a valid fitted classifier.")
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"Classification threshold must be between 0.0 and 1.0, received {threshold}.")

    expected = list(expected_columns)
    if hasattr(model_pipeline, "feature_names_in_"):
        trained_cols = list(model_pipeline.feature_names_in_)
        if trained_cols != expected:
            raise ValueError(
                f"Feature schema mismatch for '{model_label}': expected {len(trained_cols)} features."
            )

    X_row = validate_and_build_transaction_df(transaction_input, expected_columns=expected)

    fraud_proba = None
    legit_proba = None
    if hasattr(model_pipeline, "predict_proba"):
        probs = model_pipeline.predict_proba(X_row)[0]
        legit_proba = float(probs[0])
        fraud_proba = float(probs[1])

    thr = float(threshold)
    if fraud_proba is not None and abs(thr - 0.5) > 1e-12:
        pred_class = int(fraud_proba >= thr)
    else:
        pred_class = int(model_pipeline.predict(X_row)[0])

    input_signature = (
        model_key,
        round(thr, 6),
        tuple(float(X_row[col].iloc[0]) for col in expected),
    )

    return {
        "model_key": model_key,
        "model_label": model_label,
        "predicted_class": pred_class,
        "prediction_label": "Fraud" if pred_class == 1 else "Legitimate",
        "fraud_probability": fraud_proba,
        "legitimate_probability": legit_proba,
        "decision_threshold": thr if fraud_proba is not None else None,
        "feature_vector": X_row,
        "input_signature": input_signature,
    }


def explain_transaction_prediction(
    model_pipeline: Pipeline,
    transaction_input: Union[Mapping[str, Any], pd.DataFrame],
    expected_columns: Sequence[str] = TRANSACTION_FEATURE_ORDER,
    top_k: int = 6,
) -> Dict[str, Any]:
    """
    Computes exact local feature contributions for a single transaction using the
    fitted Pipeline's StandardScaler and LogisticRegression coefficients.

    For standardized input x_scaled = (x - mu) / sigma, the linear log-odds are:
        z = intercept + sum_i (coef_i * x_scaled_i)
    where each term c_i = coef_i * x_scaled_i is the exact additive log-odds
    contribution toward Fraud (> 0) or Legitimate (< 0).
    """
    if not isinstance(model_pipeline, Pipeline) or "scaler" not in model_pipeline.named_steps or "classifier" not in model_pipeline.named_steps:
        raise ValueError("Explainability requires a fitted Pipeline with 'scaler' and 'classifier' steps.")

    expected = list(expected_columns)
    X_row = validate_and_build_transaction_df(transaction_input, expected_columns=expected)

    scaler = model_pipeline.named_steps["scaler"]
    classifier = model_pipeline.named_steps["classifier"]

    X_scaled = scaler.transform(X_row)[0]
    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    contributions = coefs * X_scaled
    logit = float(intercept + np.sum(contributions))

    items = []
    for idx, col in enumerate(expected):
        contrib = float(contributions[idx])
        items.append(
            {
                "feature": col,
                "raw_value": float(X_row[col].iloc[0]),
                "scaled_value": float(X_scaled[idx]),
                "coefficient": float(coefs[idx]),
                "contribution": contrib,
                "abs_contribution": abs(contrib),
                "direction": "fraud" if contrib >= 0 else "legitimate",
            }
        )

    sorted_items = sorted(items, key=lambda d: d["abs_contribution"], reverse=True)
    top_fraud_drivers = [d for d in sorted_items if d["contribution"] > 0][:top_k]
    top_legit_drivers = [d for d in sorted_items if d["contribution"] < 0][:top_k]

    return {
        "intercept": intercept,
        "logit": logit,
        "top_contributors": sorted_items[:top_k],
        "top_fraud_drivers": top_fraud_drivers,
        "top_legit_drivers": top_legit_drivers,
        "all_contributions": sorted_items,
    }


def get_model_coefficients(
    model_pipeline: Pipeline,
    expected_columns: Sequence[str] = TRANSACTION_FEATURE_ORDER,
) -> pd.DataFrame:
    """
    Returns the fitted Logistic Regression standardized feature weights sorted by
    absolute magnitude for global model interpretability.
    """
    if not isinstance(model_pipeline, Pipeline) or "classifier" not in model_pipeline.named_steps:
        raise ValueError("Expected a fitted Pipeline containing a 'classifier' step.")
    coefs = model_pipeline.named_steps["classifier"].coef_[0]
    rows = [
        {
            "Feature": col,
            "Coefficient": float(w),
            "Abs Weight": abs(float(w)),
            "Direction": "Increases fraud log-odds" if float(w) >= 0 else "Decreases fraud log-odds",
        }
        for col, w in zip(expected_columns, coefs)
    ]
    return pd.DataFrame(rows).sort_values("Abs Weight", ascending=False).reset_index(drop=True)


# =========================================================================
# PHASE 3: VECTORIZED CLASSIFICATION THRESHOLD SIMULATOR
# =========================================================================
def evaluate_at_threshold(
    y_true: Union[pd.Series, np.ndarray],
    y_proba: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """
    Efficiently computes confusion matrix counts and classification metrics at an
    arbitrary probability threshold using precomputed held-out probabilities.
    Does NOT retrain any model.
    """
    thr = float(threshold)
    if not (0.0 <= thr <= 1.0):
        raise ValueError(f"Threshold must be between 0.0 and 1.0, received {threshold}.")

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_proba, dtype=np.float64)
    y_pred = (p_arr >= thr).astype(np.int64)

    tp = int(np.sum((y_arr == 1) & (y_pred == 1)))
    fp = int(np.sum((y_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_arr == 1) & (y_pred == 0)))
    tn = int(np.sum((y_arr == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "threshold": thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "accuracy": float(accuracy),
        "fpr": float(fpr),
        "confusion_matrix": np.array([[tn, fp], [fn, tp]], dtype=np.int64),
    }


def compute_threshold_sweep(
    y_true: Union[pd.Series, np.ndarray],
    y_proba_base: np.ndarray,
    y_proba_bal: np.ndarray,
    thresholds: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """
    Sweeps across thresholds and computes Precision, Recall, F1, FP, and FN
    for both Standard and Balanced Logistic Regression.
    """
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)

    rows = []
    for t in thresholds:
        m_base = evaluate_at_threshold(y_true, y_proba_base, float(t))
        m_bal = evaluate_at_threshold(y_true, y_proba_bal, float(t))
        rows.append(
            {
                "threshold": float(t),
                "base_precision": m_base["precision"],
                "base_recall": m_base["recall"],
                "base_f1": m_base["f1_score"],
                "base_fp": m_base["fp"],
                "base_fn": m_base["fn"],
                "bal_precision": m_bal["precision"],
                "bal_recall": m_bal["recall"],
                "bal_f1": m_bal["f1_score"],
                "bal_fp": m_bal["fp"],
                "bal_fn": m_bal["fn"],
            }
        )
    return pd.DataFrame(rows)


def plot_threshold_precision_recall(
    y_true: Union[pd.Series, np.ndarray],
    y_proba_base: np.ndarray,
    y_proba_bal: np.ndarray,
    threshold: float,
    metrics_base: Dict[str, Any],
    metrics_bal: Dict[str, Any],
    dark_theme: bool = True,
) -> plt.Figure:
    """
    Plots Precision-Recall curves for both models alongside the live operating
    points corresponding to the user's selected threshold.
    """
    fig_bg = "#111114" if dark_theme else "#ffffff"
    text_color = "#F5F5F5" if dark_theme else "#111111"
    muted_color = "#A1A1AA" if dark_theme else "#555555"
    border_color = "#27272A" if dark_theme else "#cccccc"

    fig, (ax_pr, ax_sweep) = plt.subplots(1, 2, figsize=(11.2, 4.4), facecolor=fig_bg)
    for ax in (ax_pr, ax_sweep):
        ax.set_facecolor(fig_bg)
        ax.grid(True, linestyle="--", alpha=0.45, color=border_color)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted_color, labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(border_color)
        ax.spines["bottom"].set_color(border_color)

    # Left panel: Precision vs Recall Curve with live operating markers
    p_base, r_base, _ = precision_recall_curve(y_true, y_proba_base)
    p_bal, r_bal, _ = precision_recall_curve(y_true, y_proba_bal)
    ax_pr.plot(r_base, p_base, color="#60A5FA", linewidth=1.8, alpha=0.85, label="Standard LR Curve")
    ax_pr.plot(r_bal, p_bal, color="#A78BFA", linewidth=1.8, alpha=0.85, label="Balanced LR Curve")

    ax_pr.scatter(
        [metrics_base["recall"]],
        [metrics_base["precision"]],
        color="#93C5FD",
        edgecolor="#09090B",
        s=90,
        zorder=5,
        label=f"Standard @ {threshold:.2f} (R={metrics_base['recall']:.1%}, P={metrics_base['precision']:.1%})",
    )
    ax_pr.scatter(
        [metrics_bal["recall"]],
        [metrics_bal["precision"]],
        color="#C4B5FD",
        edgecolor="#09090B",
        s=90,
        zorder=5,
        label=f"Balanced @ {threshold:.2f} (R={metrics_bal['recall']:.1%}, P={metrics_bal['precision']:.1%})",
    )
    ax_pr.set_title("Precision vs. Recall Operating Point", fontsize=10.8, fontweight="bold", color=text_color, pad=10)
    ax_pr.set_xlabel("Recall (Fraud Catch Rate)", fontsize=9.5, color=muted_color)
    ax_pr.set_ylabel("Precision", fontsize=9.5, color=muted_color)
    ax_pr.set_xlim(-0.02, 1.03)
    ax_pr.set_ylim(-0.02, 1.04)
    leg_pr = ax_pr.legend(loc="lower left", frameon=True, facecolor="#19191E", edgecolor=border_color, fontsize=8)
    for t in leg_pr.get_texts():
        t.set_color(text_color)

    # Right panel: Threshold vs Recall & Precision trade-off sweep
    sweep = compute_threshold_sweep(y_true, y_proba_base, y_proba_bal, thresholds=np.linspace(0.05, 0.95, 46))
    ax_sweep.plot(sweep["threshold"], sweep["bal_recall"], color="#C4B5FD", linewidth=2.0, label="Balanced Recall")
    ax_sweep.plot(sweep["threshold"], sweep["bal_precision"], color="#67E8F9", linewidth=1.8, linestyle="--", label="Balanced Precision")
    ax_sweep.plot(sweep["threshold"], sweep["base_recall"], color="#60A5FA", linewidth=1.8, alpha=0.85, label="Standard Recall")
    ax_sweep.axvline(threshold, color="#F87171", linestyle=":", linewidth=1.6, label=f"Selected Threshold ({threshold:.2f})")

    ax_sweep.set_title("Metrics Across Probability Thresholds", fontsize=10.8, fontweight="bold", color=text_color, pad=10)
    ax_sweep.set_xlabel("Classification Threshold", fontsize=9.5, color=muted_color)
    ax_sweep.set_ylabel("Score", fontsize=9.5, color=muted_color)
    ax_sweep.set_xlim(0.03, 0.97)
    ax_sweep.set_ylim(-0.02, 1.04)
    leg_sw = ax_sweep.legend(loc="center left", frameon=True, facecolor="#19191E", edgecolor=border_color, fontsize=8)
    for t in leg_sw.get_texts():
        t.set_color(text_color)

    plt.tight_layout(pad=1.5)
    return fig


def plot_threshold_confusion_matrices(
    metrics_base: Dict[str, Any],
    metrics_bal: Dict[str, Any],
    threshold: float,
    dark_theme: bool = True,
) -> plt.Figure:
    """
    Renders dynamic side-by-side confusion matrices for both models at a given threshold.
    """
    fig_bg = "#111114" if dark_theme else "#ffffff"
    text_color = "#F5F5F5" if dark_theme else "#111111"
    muted_color = "#A1A1AA" if dark_theme else "#555555"
    border_color = "#27272A" if dark_theme else "#cccccc"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=fig_bg)
    configs = [
        (metrics_base, f"Standard LR (Threshold = {threshold:.2f})", sns.dark_palette("#60A5FA", as_cmap=True), "#93C5FD"),
        (metrics_bal, f"Balanced LR (Threshold = {threshold:.2f})", sns.dark_palette("#A78BFA", as_cmap=True), "#C4B5FD"),
    ]

    for ax, (res, title, cmap, title_accent) in zip(axes, configs):
        ax.set_facecolor(fig_bg)
        sns.heatmap(
            res["confusion_matrix"],
            annot=True,
            fmt=",d",
            cmap=cmap,
            cbar=False,
            ax=ax,
            linewidths=0.8,
            linecolor=border_color,
            annot_kws={"size": 12, "weight": "bold", "color": text_color},
            xticklabels=["Legitimate (0)", "Fraud (1)"],
            yticklabels=["Legitimate (0)", "Fraud (1)"],
        )
        ax.set_title(
            f"{title}\nTP: {res['tp']} · FN: {res['fn']} · FP: {res['fp']:,}",
            fontsize=10.5,
            fontweight="bold",
            color=title_accent if dark_theme else "#111111",
            pad=10,
        )
        ax.set_xlabel("Predicted Label", fontsize=9.5, color=muted_color)
        ax.set_ylabel("True Label", fontsize=9.5, color=muted_color)
        ax.tick_params(colors=text_color, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(border_color)
            spine.set_linewidth(0.8)

    plt.tight_layout(pad=1.5)
    return fig


# =========================================================================
# PHASE 4: BATCH CSV VALIDATION & DUAL-MODEL PREDICTION
# =========================================================================
def validate_and_prepare_batch_df(
    raw_df: pd.DataFrame,
    expected_columns: Sequence[str] = TRANSACTION_FEATURE_ORDER,
) -> Dict[str, Any]:
    """
    Strictly validates an uploaded batch transaction CSV DataFrame:
    - Rejects empty DataFrames or missing required feature columns.
    - Isolates optional 'Class' column so it is NEVER used as an input feature.
    - Coerces numeric features safely and excludes rows with missing, non-numeric,
      non-finite, or negative Time/Amount values, reporting skipped row details.
    """
    if raw_df is None or not isinstance(raw_df, pd.DataFrame):
        raise ValueError("Uploaded data must be a valid tabular CSV dataset.")
    if raw_df.empty:
        raise ValueError("Uploaded CSV file contains 0 rows.")

    expected = list(expected_columns)
    missing_cols = [col for col in expected if col not in raw_df.columns]
    if missing_cols:
        preview = ", ".join(missing_cols[:8])
        suffix = f" (+{len(missing_cols) - 8} more)" if len(missing_cols) > 8 else ""
        raise ValueError(
            f"Incompatible CSV schema: missing {len(missing_cols)} required column(s): {preview}{suffix}. "
            f"Expected 30 feature columns: Time, V1 through V28, and Amount."
        )

    has_class_col = "Class" in raw_df.columns
    work_df = raw_df[expected].copy()

    # Coerce every expected feature to numeric; non-numeric entries become NaN
    for col in expected:
        if work_df[col].dtype == bool:
            work_df[col] = np.nan
        else:
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

    finite_mask = np.isfinite(work_df.to_numpy(dtype=np.float64)).all(axis=1)
    non_neg_mask = (work_df["Time"] >= 0.0) & (work_df["Amount"] >= 0.0)
    valid_mask = pd.Series(finite_mask, index=work_df.index) & non_neg_mask

    valid_features = work_df.loc[valid_mask].astype(np.float64).copy()
    invalid_indices = [int(i) for i in work_df.index[~valid_mask].tolist()]

    if valid_features.empty:
        raise ValueError(
            "No valid transaction rows remain after validation. All rows contain missing, "
            "non-numeric, non-finite, or negative Time/Amount values."
        )

    isolated_class: Optional[pd.Series] = None
    if has_class_col:
        cls_coerced = pd.to_numeric(raw_df.loc[valid_mask, "Class"], errors="coerce")
        if cls_coerced.isin([0, 1]).all():
            isolated_class = cls_coerced.astype(np.int64)

    return {
        "features_df": valid_features,
        "valid_row_indices": [int(i) for i in valid_features.index.tolist()],
        "invalid_row_indices": invalid_indices,
        "total_uploaded_rows": int(len(raw_df)),
        "valid_rows_count": int(len(valid_features)),
        "skipped_rows_count": int(len(invalid_indices)),
        "isolated_class": isolated_class,
    }


def predict_batch_transactions(
    features_df: pd.DataFrame,
    baseline_pipeline: Pipeline,
    balanced_pipeline: Pipeline,
    threshold: float = 0.5,
    isolated_class: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """
    Runs both trained scikit-learn Pipelines on validated batch transactions
    at the chosen classification threshold, preserving exact preprocessing.
    """
    thr = float(threshold)
    if not (0.0 <= thr <= 1.0):
        raise ValueError(f"Threshold must be between 0.0 and 1.0, received {threshold}.")

    X_ordered = features_df[TRANSACTION_FEATURE_ORDER].astype(np.float64)

    p_base = baseline_pipeline.predict_proba(X_ordered)[:, 1]
    p_bal = balanced_pipeline.predict_proba(X_ordered)[:, 1]

    if abs(thr - 0.5) > 1e-12:
        pred_base = (p_base >= thr).astype(np.int64)
        pred_bal = (p_bal >= thr).astype(np.int64)
    else:
        pred_base = baseline_pipeline.predict(X_ordered).astype(np.int64)
        pred_bal = balanced_pipeline.predict(X_ordered).astype(np.int64)

    results_df = pd.DataFrame(
        {
            "Row_Index": X_ordered.index.astype(int),
            "Time": X_ordered["Time"].to_numpy(),
            "Amount": X_ordered["Amount"].to_numpy(),
            "Balanced_Class": pred_bal,
            "Balanced_Prediction": np.where(pred_bal == 1, "Fraud", "Legitimate"),
            "Balanced_Fraud_Prob": np.round(p_bal, 6),
            "Standard_Class": pred_base,
            "Standard_Prediction": np.where(pred_base == 1, "Fraud", "Legitimate"),
            "Standard_Fraud_Prob": np.round(p_base, 6),
            "Models_Agree": np.where(pred_bal == pred_base, "Yes", "No"),
        }
    )

    if isolated_class is not None and len(isolated_class) == len(results_df):
        results_df["Isolated_Ground_Truth"] = np.where(
            isolated_class.to_numpy() == 1, "Fraud (1)", "Legitimate (0)"
        )

    total = len(results_df)
    bal_fraud = int(np.sum(pred_bal == 1))
    bal_legit = int(total - bal_fraud)
    base_fraud = int(np.sum(pred_base == 1))
    base_legit = int(total - base_fraud)

    return {
        "results_df": results_df,
        "threshold": thr,
        "total_transactions": int(total),
        "balanced_fraud_count": bal_fraud,
        "balanced_legit_count": bal_legit,
        "balanced_fraud_pct": (bal_fraud / total) * 100.0 if total > 0 else 0.0,
        "standard_fraud_count": base_fraud,
        "standard_legit_count": base_legit,
        "standard_fraud_pct": (base_fraud / total) * 100.0 if total > 0 else 0.0,
    }


if __name__ == "__main__":
    from data_utils import load_dataset

    print("=" * 65)
    print("   FRAUDLENS MACHINE LEARNING EXPERIMENT: CLASS WEIGHTING STUDY   ")
    print("=" * 65)

    data = load_dataset()
    results = run_experiment(data)

    print("\n" + "=" * 25 + " EVALUATION REPORTS " + "=" * 25)
    print("\n--- Standard Logistic Regression Report ---")
    print(results["results_baseline"]["report"])

    print("\n--- Balanced Logistic Regression Report ---")
    print(results["results_balanced"]["report"])

    print("\n" + "=" * 25 + " SIDE-BY-SIDE COMPARISON " + "=" * 25)
    print(results["comparison_df"].to_string(index=False))
