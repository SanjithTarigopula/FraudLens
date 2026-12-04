# FRAUDLENS: TECHNICAL ARCHITECTURE & IMPLEMENTATION GUIDE
## Comprehensive Technical Explanation for 5th-Semester CSE College Review

This document provides a line-by-line, module-by-module technical breakdown of the **FraudLens** codebase, machine learning pipeline, mathematical algorithms, and visualization system.

---

## 1. Project Source File Breakdown

The FraudLens repository follows a clean, modular architecture separating data processing, machine learning logic, automated verification, and user interface presentation:

```text
FraudLens/
├── app.py                      # Interactive Streamlit Web Application (Cyberpunk Theme)
├── data_utils.py               # Dataset Ingestion, Validation, & Statistical Profiling
├── model.py                    # Scikit-Learn Pipeline, Training, Evaluation, & Visualizations
├── requirements.txt            # Project Dependencies
├── .gitignore                  # Git Exclusion Configuration
├── .streamlit/
│   ├── config.toml             # Headless & Port Configuration
│   └── credentials.toml        # Local Credentials Override
├── tests/ (or root test scripts)
│   ├── test_data_validation.py     # 6-Step Automated Ingestion Validation Tests
│   ├── test_model_experiment.py    # 4-Step Pipeline & Split Integrity Tests
│   └── test_transaction_feature.py # Live Single-Transaction Inference Tests
└── docs/
    ├── PROJECT_DOCUMENTATION.md    # Formal Mini-Project Report
    ├── TECHNICAL_EXPLANATION.md    # In-Depth Technical & Algorithmic Guide (This File)
    └── VIVA_PREPARATION.md         # Comprehensive Viva Defense Questions & Answers
```

---

### 1.1 `data_utils.py` (Data Engineering & Validation)

`data_utils.py` is the data engineering foundation of FraudLens. Its purpose is to load, validate, and summarize the dataset safely while strictly adhering to data privacy and integrity principles.

#### Key Functions & Implementation Details:

1. **`load_dataset(filepath: str) -> pd.DataFrame`**:
   - **Path Resolution**: Uses `pathlib.Path` to resolve the relative/absolute location of `data/creditcard.csv`.
   - **Existence Verification**: If the file does not exist, it raises a formatted `FileNotFoundError` with clear recovery instructions for the user (Kaggle download URL and destination path).
   - **Empty File Protection**: Catches `pd.errors.EmptyDataError` and zero-row dataframes, raising a descriptive `ValueError`.
   - **Schema Enforcement**: Asserts that all **31 required columns** exist: `Time`, `V1` through `V28`, `Amount`, and `Class`. If columns are missing, it identifies the exact missing names.
   - **Binary Target Enforcement**: Checks that the unique values in the `Class` column are strictly a subset of `{0, 1}`.
   - **Integrity Rule**: Never silently drops or imputes rows, preserving the authentic empirical fraud rate of 0.1727%.

2. **`get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]`**:
   - Computes aggregated telemetry without exposing individual customer rows:
     - `total_rows`: Total number of records (284,807).
     - `total_columns`: Total number of attributes (31).
     - `missing_values`: Total null count across all cells (`df.isnull().sum().sum()` = 0).
     - `duplicate_rows`: Identical rows detected (`df.duplicated().sum()` = 1,081).
     - `legit_count` & `fraud_count`: Class 0 (284,315) vs Class 1 (492).
     - `legit_percentage` & `fraud_percentage`: 99.8273% vs 0.1727%.
     - `imbalance_ratio`: Formatted ratio (`1 : 577.88`).

3. **`display_dataset_summary(summary: Dict[str, Any])`**:
   - Outputs a clean, formatted ASCII terminal report for CLI execution.

---

### 1.2 `model.py` (Machine Learning Experiment & Visualization)

`model.py` contains the scientific machine learning core of FraudLens. It handles feature isolation, stratified splitting, pipeline construction, model training, metric evaluation, and dark-themed plot generation.

#### Key Functions & Implementation Details:

1. **`split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]`**:
   - Drops `Class` from the feature matrix: `X = df.drop(columns=['Class']).copy()`.
   - Isolates the target vector: `y = df['Class'].copy()`.
   - **Target Isolation**: Guarantees that the label `Class` is NEVER fed as an input feature during training or inference.

2. **`create_stratified_split(X, y, test_size=0.2, random_state=42)`**:
   - Uses `train_test_split(..., stratify=y, test_size=0.2, random_state=42)`.
   - **Why Stratification is Mandatory**: Without `stratify=y`, a random split on an imbalanced dataset might allocate disproportionately fewer fraud cases to the test set, creating evaluation variance. Stratification ensures both training (80%) and testing (20%) folds maintain identical 0.1727% fraud rates:
     - Training Set: 227,845 records (394 frauds, 227,451 legit).
     - Testing Set: 56,962 records (98 frauds, 56,864 legit).

3. **`build_pipeline(class_weight=None, random_state=42, max_iter=1000) -> Pipeline`**:
   - Constructs a scikit-learn `Pipeline` chaining:
     1. `StandardScaler()`
     2. `LogisticRegression(class_weight=class_weight, random_state=42, max_iter=1000, solver='lbfgs')`
   - **Data Leakage Immunity**: Feature standardization parameters ($\mu$ and $\sigma$) are computed strictly during `pipeline.fit(X_train, y_train)`. The test set `X_test` is transformed using the training parameters, preventing statistical leakage.

4. **`evaluate_model(pipeline, X_test, y_test, model_name) -> Dict[str, Any]`**:
   - Evaluates a fitted pipeline on held-out test data.
   - Computes:
     - `accuracy_score(y_test, y_pred)`
     - `precision_score(y_test, y_pred, pos_label=1, zero_division=0)`
     - `recall_score(y_test, y_pred, pos_label=1, zero_division=0)`
     - `f1_score(y_test, y_pred, pos_label=1, zero_division=0)`
     - `average_precision_score(y_test, y_proba, pos_label=1)` (PR-AUC)
     - `roc_auc_score(y_test, y_proba)`
     - `confusion_matrix(y_test, y_pred)` $\rightarrow$ `tn, fp, fn, tp`
   - Explicitly designates `pos_label=1` (Fraud is the positive class).

5. **`compare_models(results_baseline, results_balanced) -> pd.DataFrame`**:
   - Builds a clean side-by-side tabular comparison of all scalar metrics.

6. **`plot_confusion_matrices(results_baseline, results_balanced, dark_theme=True) -> plt.Figure`**:
   - Renders side-by-side Seaborn heatmaps styled in the Cyberpunk dark theme (`#090e0b` background, `#38ff8e` and `#65f8ff` palettes, `#f8fffa` text annotations).

7. **`plot_metrics_comparison_bar_chart(results_baseline, results_balanced, dark_theme=True) -> plt.Figure`**:
   - Generates a grouped bar chart contrasting Precision, Recall, and F1-Score with percentage labels.

8. **`run_experiment(df, test_size=0.2, random_state=42) -> Dict[str, Any]`**:
   - Orchestrates the full experiment from splitting through training both models and returning an experiment bundle.

---

### 1.3 `app.py` (Streamlit Cyberpunk Web Dashboard)

`app.py` delivers an interactive, responsive user experience inspired by modern cyber-threat intelligence centers:

- **Centralized CSS Theme**: Injects custom CSS styling the Streamlit container (`.stApp`), sidebar (`[data-testid="stSidebar"]`), metrics (`[data-testid="stMetric"]`), dataframes, and buttons.
- **Color Architecture**:
  - Background: `#020303` (Ground)
  - Panels / Cards: `#090e0b` (Plate)
  - Neon Green: `#38ff8e` (Primary action, balanced model, high recall)
  - Cyan: `#65f8ff` (Secondary action, baseline model, legit class)
  - Magenta: `#ff65d8` (Alerts, fraud class, risk warnings)
  - Typography: IBM Plex Sans and IBM Plex Mono
- **Caching Architecture**:
  - `@st.cache_data` for `get_cached_dataset()`: Caches the 144MB DataFrame in RAM so page switching incurs 0ms reload latency.
  - `@st.cache_resource` for `get_cached_experiment_results(_df)`: Caches the fitted scikit-learn pipelines and evaluation metrics across sessions so the model trains only once on startup (~12 seconds).
- **Navigation Router**:
  - `st.sidebar.radio` controls seamless switching across 5 operational views:
    1. `Home`
    2. `Dataset Explorer`
    3. `Model Comparison`
    4. `Test a Transaction`
    5. `Help & Guide`

---

## 2. In-Depth Machine Learning Theory

### 2.1 The Logistic Regression Formulation

Logistic Regression is a linear classification model that computes a weighted sum of input features and maps the result to a probability value between 0 and 1 via the standard logistic (sigmoid) function.

For a feature vector $\mathbf{x} = [x_1, x_2, \dots, x_{30}]^T$:

1. **Linear Predictor (Logit)**:
   $$z = \mathbf{w}^T \mathbf{x} + b = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_{30} x_{30}$$
   Where $\mathbf{w}$ represents feature weights and $b$ is the intercept.

2. **The Sigmoid Activation Function**:
   $$P(y=1 \mid \mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

3. **Decision Rule**:
   $$\hat{y} = \begin{cases} 1 & \text{if } P(y=1 \mid \mathbf{x}) \ge 0.50 \\ 0 & \text{if } P(y=1 \mid \mathbf{x}) < 0.50 \end{cases}$$

4. **Loss Function (Binary Cross-Entropy / Log Loss)**:
   $$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln(\hat{y}_i) + (1 - y_i) \ln(1 - \hat{y}_i) \right]$$

---

### 2.2 The Class Imbalance Problem & The Accuracy Paradox

In the FraudLens dataset, the class distribution is:
- **Legitimate ($Class=0$)**: $284,315$ transactions ($99.8273\%$)
- **Fraudulent ($Class=1$)**: $492$ transactions ($0.1727\%$)

#### The Mathematical Trap of Accuracy:
Accuracy is defined as:
$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

If a classifier unconditionally predicts $\hat{y}_i = 0$ for all transactions without inspecting any feature values:
- $\text{TN} = 284,315$
- $\text{TP} = 0$
- $\text{FP} = 0$
- $\text{FN} = 492$

$$\text{Accuracy} = \frac{0 + 284,315}{284,807} = 99.8273\%$$

This model achieves **99.83% accuracy** while catching **0% of fraudulent attacks**. In banking fraud detection, overall accuracy is a fundamentally invalid and dangerous metric.

---

### 2.3 Mathematics of `class_weight='balanced'`

Cost-sensitive learning modifies the loss function by assigning distinct weight coefficients $w_j$ to each class $j \in \{0, 1\}$.

In scikit-learn, the formula implemented for `'balanced'` weighting is:
$$w_j = \frac{N_{\text{total}}}{K \times N_j}$$

Where:
- $N_{\text{total}} = 227,845$ (Total training instances)
- $K = 2$ (Total number of classes)
- $N_0 = 227,451$ (Legitimate training instances)
- $N_1 = 394$ (Fraudulent training instances)

#### Step-by-Step Calculation:
1. **Weight for Legitimate Class ($w_0$)**:
   $$w_0 = \frac{227,845}{2 \times 227,451} = \frac{227,845}{454,902} \approx 0.500866$$

2. **Weight for Fraudulent Class ($w_1$)**:
   $$w_1 = \frac{227,845}{2 \times 394} = \frac{227,845}{788} \approx 289.143401$$

3. **Effective Penalty Ratio**:
   $$\text{Ratio} = \frac{w_1}{w_0} = \frac{289.143401}{0.500866} \approx 577.28$$

#### Impact on the Optimization Gradient:
The weighted cost function minimized by the L-BFGS optimizer is:
$$\mathcal{L}_{\text{balanced}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N w_{y_i} \left[ y_i \ln(\hat{y}_i) + (1 - y_i) \ln(1 - \hat{y}_i) \right]$$

Because $w_1 \approx 289$ and $w_0 \approx 0.5$, any misclassification of an actual fraud sample generates a gradient update **~577 times larger** than a misclassification of a legitimate transaction. This pushes the decision boundary toward the majority class, increasing sensitivity (Recall) for the rare fraud class.

---

## 3. Evaluation Metrics Demystified

In FraudLens, evaluation focuses on metrics appropriate for rare event detection:

| Metric | Mathematical Formula | Meaning in Credit Card Fraud | FraudLens Baseline | FraudLens Balanced |
| :--- | :---: | :--- | :---: | :---: |
| **Recall (Sensitivity)** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | Percentage of actual fraud cases caught by the system | 63.27% (62/98) | **91.84% (90/98)** |
| **Precision** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ | When the model raises a fraud alert, how often is it right? | **82.67%** (62/75) | 6.10% (90/1476) |
| **F1-Score** | $2 \cdot \frac{\text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}$ | Harmonic mean balancing false alarms against missed frauds | **0.7168** | 0.1144 |
| **PR-AUC** | $\sum (R_n - R_{n-1}) P_n$ | Area under Precision-Recall Curve across all thresholds | **0.7414** | 0.7190 |
| **ROC-AUC** | $\int \text{TPR} \, d(\text{FPR})$ | Probability of ranking a random fraud above a random legit | 0.9605 | **0.9721** |
| **False Negatives** | $\text{FN}$ | **Catastrophic Misses**: Undetected financial theft | 36 Missed | **8 Missed (-77.8%)** |
| **False Positives** | $\text{FP}$ | **False Alarms**: Legitimate cardholders sent 2FA prompt | **13 Alarms** | 1,386 Alarms |

### The Precision-Recall Trade-Off & Banking Economics
Why did Precision decrease from 82.67% to 6.10% in the Balanced model?
- Because the legitimate class is enormous (56,864 test samples), even an exceptionally low False Positive Rate of **2.43%** generates 1,386 false alerts ($56,864 \times 0.0243 \approx 1,386$).
- In financial risk management:
  - **Cost of a False Negative**: Direct financial chargeback, reimbursement, merchant arbitration, regulatory fines (Average: **\$500 to \$1,500+**).
  - **Cost of a False Positive**: Sending an automated SMS OTP or push notification to the customer's smartphone (Average: **\$0.02 to \$0.10**).
- Therefore, a bank is eager to accept 1,386 automated SMS verifications to recover 28 additional stolen credit card charges.

---

## 4. Verification and Testing

FraudLens includes three automated test suites ensuring zero regressions:

1. **`test_data_validation.py`**:
   - Validates real CSV loading (284,807 rows, 31 columns).
   - Validates summary calculation integrity (no row deletion).
   - Tests error handling: missing file (`FileNotFoundError`), missing columns (`ValueError`), invalid labels (`ValueError`), empty files (`ValueError`).
2. **`test_model_experiment.py`**:
   - Asserts feature isolation (`Class` dropped from `X`).
   - Asserts train/test partition integrity (227,845 train / 56,962 test, 0 overlap).
   - Asserts `StandardScaler` is encapsulated in `Pipeline` and fitted only on `X_train`.
   - Asserts both models evaluate on the exact same held-out test data.
3. **`test_transaction_feature.py`**:
   - Tests single-row pipeline inference.
   - Tests row 541 (Fraud) and row 0 (Legit).
   - Asserts probability outputs are bounded in $[0, 1]$.
   - Verifies target isolation during live prediction.
