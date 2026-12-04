# FRAUDLENS: CREDIT CARD FRAUD DETECTION USING MACHINE LEARNING
## An Imbalance-Aware Comparative Study — Project Documentation Report

**Academic Degree**: Bachelor of Technology (B.Tech) in Computer Science & Engineering (5th Semester)  
**Project Title**: FraudLens — Credit Card Fraud Detection Using Machine Learning  
**Domain**: Applied Machine Learning, Cyber-Financial Surveillance, Cost-Sensitive Learning  
**Core Technologies**: Python 3.9+, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Streamlit  

---

## 1. Introduction

Modern digital commerce relies heavily on credit card transactions, processing hundreds of billions of dollars daily. With this volume comes fraudulent financial transactions—unauthorized card charges, stolen credentials, synthetic identities, and account takeovers.

Credit card fraud detection is fundamentally an **extreme rare-event classification problem**. In real-world cardholder datasets, fraudulent transactions account for less than **0.2%** of all network activity. Standard machine learning classifiers trained on such data naturally prioritize the majority class, achieving superficially near-perfect overall accuracy while failing to detect the actual fraudulent attacks.

**FraudLens** was conceived and engineered as an empirical comparative investigation into cost-sensitive learning. By comparing **Standard Logistic Regression** (an unweighted baseline) against **Cost-Sensitive Logistic Regression** (`class_weight="balanced"`), FraudLens isolates and analyzes how modifying the optimization loss function can elevate fraud recall from **63.27% to 91.84%** without requiring complex deep neural networks, external resampling dependencies, or GPU infrastructure.

---

## 2. Literature Survey & Context

Traditional approaches to class imbalance in financial fraud classification generally fall into three paradigms:

1. **Data-Level Techniques (Resampling)**:
   - *Random Undersampling (RUS)*: Discards majority-class instances to balance the ratio. While computationally inexpensive, it discards over 99% of valuable transaction history, resulting in high variance and degraded generalization.
   - *Synthetic Minority Over-sampling Technique (SMOTE)*: Interpolates synthetic instances between minority neighbors. While effective in low-dimensional spaces, SMOTE can generate unrealistic feature vectors in PCA-transformed spaces, introduce synthetic noise, and significantly increase training memory overhead.
2. **Algorithm-Level Techniques (Cost-Sensitive Learning)**:
   - Modifies the algorithm's objective function directly by penalizing classification errors on the minority class more heavily than on the majority class.
   - Requires zero synthetic data creation, preserves the natural empirical distribution of real-world transactions, and introduces negligible computational overhead during training.
3. **Ensemble & Deep Learning Methods**:
   - Random Forests, Gradient Boosted Decision Trees (XGBoost, LightGBM), and Deep Autoencoders. While capable of modeling complex nonlinear boundaries, they introduce high hyperparameter tuning complexity, risk overfitting on tiny fraud sets (N=492), and function as opaque black boxes difficult to defend in an academic viva or regulatory financial audit.

**FraudLens Research Niche**: FraudLens demonstrates that for linear decision boundaries in normalized PCA feature spaces, **cost-sensitive weighting** applied to a standard Logistic Regression pipeline achieves competitive detection rates (**91.84% Recall**) on standard consumer laptop hardware within seconds, maintaining complete mathematical interpretability.

---

## 3. Problem Statement & Research Question

### 3.1 Problem Statement
Given a credit card transaction record $\mathbf{x} \in \mathbb{R}^{30}$ consisting of elapsed transaction time, monetary transaction amount, and 28 anonymized PCA features, classify whether the transaction is **Legitimate ($y=0$)** or **Fraudulent ($y=1$)**, under conditions of severe class imbalance where fraudulent observations constitute only **0.1727%** of the dataset.

### 3.2 Formal Research Question
> *"How does class weighting affect fraud detection performance compared with an unweighted Logistic Regression baseline on the same held-out data?"*

---

## 4. Dataset Description & Preprocessing

### 4.1 Dataset Origin
- **Source**: Kaggle European Credit Card Fraud Detection Dataset (collected by the Machine Learning Group at Université Libre de Bruxelles - ULB).
- **Temporal Window**: Two consecutive days in September 2013 by European cardholders.
- **Total Volume**: 284,807 transactions.
- **Class Distribution**:
  - Legitimate Transactions ($Class = 0$): **284,315** (99.8273%)
  - Fraudulent Transactions ($Class = 1$): **492** (0.1727%)
  - Imbalance Severity: **1 fraud per 577.88 legitimate transactions**
- **Missing Values**: 0 (Clean schema).
- **Duplicate Rows**: 1,081 (Preserved to maintain the empirical distribution of cardholder shopping patterns).

### 4.2 Feature Taxonomy
- **`Time`**: Continuous integer measuring seconds elapsed between the transaction and the initial transaction in the dataset. Range: $[0, 172,792]$ seconds (~48 hours).
- **`V1` through `V28`**: Continuous numerical variables obtained through Principal Component Analysis (PCA) to preserve cardholder confidentiality and comply with PCI-DSS data privacy standards.
- **`Amount`**: Transaction monetary value in Euros (€). Exhibits extreme positive skewness (Min: €0.00, Median: €22.00, Max: €25,691.16).
- **`Class`**: Binary ground-truth target label ($0$ = Legitimate, $1$ = Fraudulent).

---

## 5. System Architecture & Methodology

```
+--------------------------------------------------------------------------+
|                        FRAUDLENS PIPELINE ARCHITECTURE                   |
+--------------------------------------------------------------------------+
                                     |
                                     v
                       [ 1. RAW CSV DATA INGESTION ]
                       - File: data/creditcard.csv
                       - Verification: Schema (31 cols), Non-null, Binary Class
                                     |
                                     v
                       [ 2. TARGET SEPARATION ]
                       - X: 30 Numerical Features (Time, V1-V28, Amount)
                       - y: Binary Target Label (Class)
                                     |
                                     v
                       [ 3. STRATIFIED TRAIN/TEST SPLIT ]
                       - Stratification: Preserves 0.1727% fraud in both folds
                       - Train Fold: 80% (227,845 samples | 394 frauds)
                       - Held-Out Test Fold: 20% (56,962 samples | 98 frauds)
                       - Random State: 42 (Strict reproducibility)
                                     |
                 +-------------------+-------------------+
                 |                                       |
                 v                                       v
   [ 4A. BASELINE PIPELINE ]               [ 4B. BALANCED PIPELINE ]
   - Step 1: StandardScaler()              - Step 1: StandardScaler()
     (Fit strictly on X_train)               (Fit strictly on X_train)
   - Step 2: LogisticRegression()          - Step 2: LogisticRegression()
     - class_weight = None                   - class_weight = 'balanced'
     - solver = 'lbfgs', max_iter=1000       - solver = 'lbfgs', max_iter=1000
                 |                                       |
                 +-------------------+-------------------+
                                     |
                                     v
             [ 5. FAIR EVALUATION ON IDENTICAL HELD-OUT TEST DATA ]
             - Evaluated on exact same 56,962 observations (98 frauds)
             - Metrics: Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC
             - Confusion Matrix: TN, FP, FN, TP (pos_label=1)
                                     |
                                     v
               [ 6. CYBERPUNK STREAMLIT INTERACTIVE DASHBOARD ]
               - Sidebar Navigation: Overview, Explorer, Comparison, Test, About
               - Live Single-Transaction Pipeline Inference & Target Isolation
```

### 5.1 Data Leakage Prevention
A critical risk in machine learning benchmarks is **data leakage**, which occurs when test set statistics influence the training process. FraudLens prevents data leakage through two design rules:
1. **Stratified Split Before Transformation**: The dataset is partitioned into training (80%) and held-out test (20%) sets prior to any scaling or feature transformations.
2. **Encapsulation via Scikit-Learn Pipeline**: `StandardScaler` is bundled directly inside a scikit-learn `Pipeline` alongside `LogisticRegression`. When `pipeline.fit(X_train, y_train)` is called, the scaling mean ($\mu$) and standard deviation ($\sigma$) are calculated exclusively on `X_train`. When evaluating on `X_test`, the scaler applies the pre-computed training parameters without observing test distribution statistics.

---

## 6. Algorithmic Formulation

### 6.1 Standard Logistic Regression (Baseline)
Logistic Regression models the posterior probability of fraud using the sigmoid logistic function:

$$P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

In the unweighted baseline, optimization minimizes the standard binary cross-entropy loss over $N$ training samples:

$$\mathcal{L}_{\text{unweighted}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$

Because legitimate transactions make up **99.83%** of the samples, errors on the majority class dominate the gradient, causing the solver to push the decision boundary away from the majority class and resulting in high false negatives for fraud.

### 6.2 Cost-Sensitive Balanced Logistic Regression
With `class_weight='balanced'`, scikit-learn weights each sample inversely proportional to its class frequency:

$$w_j = \frac{N}{K \times N_j}$$

Where:
- $N = 227,845$ (Total training samples)
- $K = 2$ (Number of classes)
- $N_0 = 227,451$ (Legitimate training samples)
- $N_1 = 394$ (Fraudulent training samples)

Calculating the exact weights applied during training:
- **Legitimate Class Weight ($w_0$)**:
  $$w_0 = \frac{227,845}{2 \times 227,451} \approx 0.5008$$
- **Fraudulent Class Weight ($w_1$)**:
  $$w_1 = \frac{227,845}{2 \times 394} \approx 289.1434$$

**The Penalty Ratio**:
$$\frac{w_1}{w_0} = \frac{289.1434}{0.5008} \approx 577.36$$

The weighted loss function becomes:

$$\mathcal{L}_{\text{balanced}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N w_{y_i} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$

Every missed fraudulent transaction incurs a loss penalty **~577 times higher** than a false alarm on a legitimate transaction, forcing the L-BFGS solver to shift the decision threshold towards capturing the minority fraud instances.

---

## 7. Experimental Results & Comparative Analysis

Both models were fitted on the 227,845 training records and evaluated on the exact same 56,962 held-out test records ($random\_state=42$).

### 7.1 Verified Performance Metrics Table

| Evaluation Metric | Standard LR (Baseline) | Balanced LR (`class_weight='balanced'`) | Absolute Difference / Impact |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **99.91%** | 97.55% | -2.36% (Exposes Accuracy Paradox) |
| **Recall (Fraud Catch Rate)** | 63.27% | **91.84%** | **+28.57%** (Massive Catch Improvement) |
| **Precision** | **82.67%** | 6.10% | -76.57% (Precision-Recall Tradeoff) |
| **F1-Score** | **0.7168** | 0.1144 | -0.6024 |
| **PR-AUC (Average Precision)** | **0.7414** | 0.7190 | -0.0224 (Comparable Precision-Recall Area) |
| **ROC-AUC** | 0.9605 | **0.9721** | +0.0116 (Superior Overall Ranking) |
| **False Negatives (Missed Frauds)** | 36 | **8** | **-28 Missed Frauds (-77.8% Loss Reduction)** |
| **False Positives (False Alarms)** | **13** | 1,386 | +1,373 (Managed via Automated SMS 2FA) |
| **True Positives (Caught Frauds)** | 62 | **90** | **+28 Additional Frauds Intercepted** |
| **True Negatives (Legit Approved)** | 56,851 | 55,478 | -1,373 |

### 7.2 Detailed Findings

1. **Massive Reduction in Financial Theft**: Out of 98 held-out fraud attempts, Standard LR missed 36 frauds (catching only 62). In contrast, Balanced LR missed only 8 frauds (catching 90), representing an immediate **77.8% reduction in undetected fraud breaches**.
2. **The Accuracy Paradox in Practice**: Standard LR achieves a higher accuracy of **99.91%** compared to Balanced LR's **97.55%**. However, choosing Standard LR based on accuracy would permit 36 unauthorized frauds to succeed.
3. **The Precision-Recall Trade-off & Banking Economics**:
   - In financial banking operations, the financial loss of a False Negative (chargebacks, merchant dispute fines, customer compensation) averages **\$500 to \$1,500+**.
   - The operational cost of a False Positive (sending an automated 2FA verification SMS or push notification) averages **\$0.02 to \$0.10**.
   - Balanced LR generates 1,386 false alarms out of 56,864 legitimate transactions (a false alarm rate of only **2.43%**), which is an acceptable operational trade-off to recover 28 additional stolen transactions.

---

## 8. Interactive Application Implementation

FraudLens provides a professional Streamlit web application with a Cyberpunk visual theme (#020303 background, #38ff8e neon green, #65f8ff cyan, #ff65d8 magenta, IBM Plex fonts) structured into five functional views:

1. **Home**: Executive landing dashboard, 4 key volume metrics, class distribution chart, compact model performance summary, and direct navigation routes.
2. **Dataset Explorer**: Tabular transaction preview, PCA confidentiality analysis, schema telemetry, and log-transformed amount distributions.
3. **Model Comparison**: Side-by-side performance metrics table, dual confusion matrix heatmaps, grouped precision/recall/F1 bar chart, and banking economic trade-off analysis.
4. **Test a Transaction**: Live inference console supporting preset historical fraud/legitimate scenarios or custom row index inputs. Enforces strict target isolation (`Class` is excluded from feature vectors) and displays model decision probabilities, risk meters, and post-prediction ground-truth audits.
5. **Help & Guide**: Structured expandable technical documentation containing complete algorithmic formulations, metric interpretations, and viva defense guides.

---

## 9. Limitations & Future Scope

### 9.1 Academic & Technical Limitations
- **Offline Historical Snapshot**: The dataset represents European card transactions over a 48-hour period in 2013; real-world fraud patterns evolve dynamically with adversarial attacker techniques.
- **PCA Anonymization**: PCA prevents feature engineering based on cardholder geography, IP velocity, cardholder device IDs, or specific merchant category codes (MCC).
- **Static Decision Cutoff**: Predictions use a fixed 0.50 probability threshold; commercial production engines dynamically calibrate thresholds based on cardholder risk tiers and transaction amounts.

### 9.2 Future Enhancements
- Integration of threshold tuning via cost-benefit curve optimization.
- Comparative evaluation with ensemble models (LightGBM, XGBoost) and synthetic sampling (SMOTE-ENN).
- Deployment of streaming event ingestion via Apache Kafka or FastAPI microservices.

---

## 10. References

1. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE Symposium Series on Computational Intelligence.
2. He, H., & Garcia, E. A. (2009). *Learning from Imbalanced Data*. IEEE Transactions on Knowledge and Data Engineering, 21(9), 1263–1284.
3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research, 16, 321–357.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
