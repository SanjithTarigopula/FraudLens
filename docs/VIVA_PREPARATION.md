# FRAUDLENS: PROJECT VIVA DEFENSE GUIDE
## 15 Essential Faculty Viva Questions & Answers for 5th Semester CSE Review

This guide prepares students to defend the **FraudLens** mini-project during an academic viva or project presentation. All metrics and architectural facts match the actual project code.

---

### Q1: What is the primary objective of your project, FraudLens?
**Answer**:
The primary objective of FraudLens is to investigate and address the **extreme class imbalance problem** in credit card fraud detection through an empirical comparative study. Specifically, we compare an unweighted **Standard Logistic Regression baseline** against a **Cost-Sensitive Balanced Logistic Regression** (`class_weight="balanced"`) on the exact same held-out test data to determine how loss weighting shifts model sensitivity from catching 63% of frauds up to catching over 91% of frauds without requiring complex deep neural networks or artificial data resampling.

---

### Q2: What dataset did you use, and what is its class distribution?
**Answer**:
We used the benchmark **Kaggle European Credit Card Fraud Detection Dataset**, collected by the ULB Machine Learning Group. It contains **284,807 transactions** recorded over two days in September 2013 by European cardholders.
- **Legitimate Transactions ($Class = 0$)**: 284,315 (99.8273%)
- **Fraudulent Transactions ($Class = 1$)**: 492 (0.1727%)
- **Imbalance Ratio**: Approximately **1 fraud for every 578 legitimate transactions**.
- **Missing Values**: Exactly 0.
- **Features**: 30 numerical features (`Time`, `V1`–`V28`, `Amount`) and 1 binary target (`Class`).

---

### Q3: Why are features V1 through V28 anonymized, and what do they represent?
**Answer**:
Due to strict customer confidentiality agreements and compliance with financial privacy regulations (such as PCI-DSS and GDPR), the original raw features—such as customer identity, credit card numbers, merchant names, device IDs, and geolocation coordinates—could not be released. The dataset providers applied **Principal Component Analysis (PCA)** to transform these sensitive attributes into 28 orthogonal numerical principal components (`V1` to `V28`). Only the `Time` (seconds elapsed) and `Amount` (transaction value in Euros) features remain in their original raw format.

---

### Q4: What is the "Accuracy Paradox" in machine learning, and why does accuracy fail for this dataset?
**Answer**:
The Accuracy Paradox occurs when a model achieves near-perfect overall accuracy while being completely useless for its intended business purpose.
Because **99.83%** of our dataset is legitimate, a trivial "Zero-Rule" baseline model that blindly predicts "Legitimate" ($0$) for every single incoming transaction will achieve:
$$\text{Accuracy} = \frac{284,315}{284,807} = 99.8273\%$$
Despite achieving almost **99.83% accuracy**, this dummy system detects **zero fraud cases** ($0\%$ Recall), allowing all 492 unauthorized thefts to succeed. Therefore, accuracy treats all errors equally and is an invalid metric for severely imbalanced problems.

---

### Q5: Why did you choose Logistic Regression instead of Random Forest, XGBoost, or Deep Neural Networks?
**Answer**:
We deliberately selected Logistic Regression for three reasons:
1. **Direct Focus on the Research Variable**: Our core research question is studying the effect of cost-sensitive class weighting. Logistic Regression provides a clean, convex mathematical optimization surface without the confounding hyperparameters of tree depth, ensemble size, or neural network architectures.
2. **Interpretability & Transparency**: In financial fraud surveillance and regulatory compliance, decision boundaries must be explainable. Logistic Regression provides direct log-odds interpretations and well-calibrated posterior probabilities via the sigmoid function.
3. **Computational Efficiency**: The entire training and evaluation cycle executes on a standard laptop CPU in under 15 seconds, requiring no external GPUs or heavy computational clusters.

---

### Q6: How does `class_weight='balanced'` work mathematically?
**Answer**:
In standard Logistic Regression, each sample has equal weight ($w_i = 1.0$) in the binary cross-entropy loss function.
With `class_weight="balanced"`, scikit-learn computes class weights inversely proportional to class frequencies using the formula:
$$w_j = \frac{N_{\text{total}}}{K \times N_j}$$
For our 80% training split ($N = 227,845$, $K = 2$, $N_0 = 227,451$, $N_1 = 394$):
- **Legitimate Class Weight ($w_0$)**:
  $$w_0 = \frac{227,845}{2 \times 227,451} \approx 0.5008$$
- **Fraudulent Class Weight ($w_1$)**:
  $$w_1 = \frac{227,845}{2 \times 394} \approx 289.1434$$

The ratio between weights is:
$$\frac{w_1}{w_0} = \frac{289.1434}{0.5008} \approx 577.3$$
This means that missing a single fraud case penalizes the loss function **~577 times more** than misclassifying a legitimate transaction, forcing the solver to adjust the decision boundary to capture the rare positive class.

---

### Q7: What were the actual experimental results of your comparison?
**Answer**:
On our held-out test set of 56,962 transactions containing 98 actual fraud cases:
- **Recall (Fraud Catch Rate)**: Increased dramatically from **63.27%** in Standard LR (62 frauds caught) to **91.84%** in Balanced LR (90 frauds caught)—an improvement of **+28.57%**.
- **Missed Frauds (False Negatives)**: Cut down from **36 missed frauds** in Standard LR to just **8 missed frauds** in Balanced LR—a **77.8% reduction in missed thefts**.
- **Precision**: Dropped from **82.67%** in Standard LR down to **6.10%** in Balanced LR.
- **Accuracy**: Dropped from **99.91%** to **97.55%**.
- **ROC-AUC**: Improved slightly from **0.9605** to **0.9721**.
- **PR-AUC**: Remained strong and comparable at **0.7414** vs **0.7190**.

---

### Q8: In your Balanced model, Precision dropped from 82.67% to 6.10%. Isn't a 6.10% Precision terrible?
**Answer**:
In typical balanced machine learning tasks, 6.10% precision might seem low. However, in **credit card fraud surveillance**, this represents a deliberate, highly beneficial operational trade-off:
1. **The Numbers**: The test set contains 56,864 legitimate transactions. To catch 91.84% of frauds, the Balanced model raised 1,386 false alarms. That corresponds to a False Positive Rate of only **2.43%** ($1,386 / 56,864$).
2. **The Financial Asymmetry**:
   - A **False Negative** (allowing an unauthorized fraud) causes direct financial theft, chargeback processing costs, and merchant penalties—averaging **\$500 to \$1,500+** per incident.
   - A **False Positive** (raising an alert on a legit cardholder) merely triggers an automated SMS One-Time Password (OTP) or mobile app confirmation prompt—costing the bank approximately **\$0.02 to \$0.10** per notification.
3. Therefore, recovering 28 additional stolen transactions by sending 1,386 automated verification SMS messages is an enormous commercial victory for the bank.

---

### Q9: What is Data Leakage, and how did your project guarantee zero data leakage?
**Answer**:
Data leakage occurs when information from outside the training fold (specifically the test set) is inadvertently used to train the model, resulting in overly optimistic, invalid evaluation metrics.
We prevented data leakage by:
1. **Stratified Split First**: Partitioning the data into 80% train and 20% test *before* any normalization or transformation.
2. **Encapsulating in Scikit-Learn Pipelines**: We wrapped `StandardScaler` inside a `Pipeline` with `LogisticRegression`.
3. **Training Isolation**: When `pipeline.fit(X_train, y_train)` is executed, `StandardScaler` calculates the feature mean ($\mu$) and standard deviation ($\sigma$) **exclusively on `X_train`**. When evaluating on `X_test`, the pre-computed training parameters are applied without inspecting test set distribution metrics.

---

### Q10: Why did you use `StandardScaler` inside a `Pipeline` instead of scaling the dataset globally?
**Answer**:
If you scale the entire dataset using `scaler.fit_transform(X)` before calling `train_test_split`, the mean and variance of the test set leak into the training features. This violates the cardinal rule of machine learning: the test set must represent completely unseen future data. Wrapping `StandardScaler` inside a scikit-learn `Pipeline` guarantees that feature scaling is calculated strictly on training observations.

---

### Q11: What is the difference between PR-AUC and ROC-AUC, and which is better for fraud detection?
**Answer**:
- **ROC-AUC (Receiver Operating Characteristic)** plots True Positive Rate vs False Positive Rate. Because the legitimate class is vast (99.83%), False Positive Rate ($FP / [FP + TN]$) remains very small even when hundreds of false alarms occur, which can make ROC-AUC look deceptively high (~0.97).
- **PR-AUC (Precision-Recall Curve / Average Precision)** plots Precision vs Recall directly. It focuses exclusively on the positive minority class (Fraud) and ignores True Negatives entirely.
- In severe class imbalance ($<1\%$ prevalence), **PR-AUC is the gold-standard evaluation metric** because it actively penalizes high false positive volumes.

---

### Q12: How does your application test individual transactions without cheating?
**Answer**:
In our "Test a Transaction" interactive console (`app.py`), we enforce **strict Target Isolation**:
1. When a user selects a dataset transaction (e.g., Row #541), the feature vector `Time, V1–V28, Amount` (30 features) is sliced separately.
2. The true label `Class` is explicitly dropped and kept in a separate variable.
3. The 30-feature vector is fed to the fitted pipeline's `.predict()` and `.predict_proba()` methods.
4. Only *after* the model has computed its decision is the ground-truth label revealed for a post-prediction diagnostic audit (identifying TP, TN, FP, or FN).

---

### Q13: Can you give an example from your dataset where Balanced LR caught a fraud that Standard LR missed?
**Answer**:
Yes! A notable benchmark example is **Dataset Row #541**:
- **Transaction Details**: Amount = €0.00 (a zero-euro authorization micro-charge), Time = 406 seconds.
- **True Label**: Class = 1 (Verified Fraudulent).
- **Standard Logistic Regression**: Output $\hat{y} = 0$ (Legitimate), predicted fraud probability = **34.77%**. Standard LR missed the fraud because it stayed below the default 50% cutoff!
- **Balanced Logistic Regression**: Output $\hat{y} = 1$ (Fraudulent), predicted fraud probability = **100.00%**. Balanced LR successfully flagged and intercepted the theft!

---

### Q14: What are the limitations of your current project?
**Answer**:
1. **Historical Static Dataset**: The transactions date back to September 2013; real-world fraud schemes continuously adapt with new adversary behaviors.
2. **PCA Anonymization**: Because original merchant names, locations, and card numbers were removed for privacy, we cannot perform domain-specific feature engineering (such as geographic velocity or device fingerprinting).
3. **Fixed 0.50 Decision Threshold**: Commercial production systems dynamically calibrate probability thresholds based on real-time customer risk tiers and monetary transaction amounts.

---

### Q15: What would be your next steps if given more time to extend this project?
**Answer**:
1. **Optimal Threshold Tuning**: Compute optimal decision cutoffs using cost curves to find the exact probability threshold that minimizes expected financial loss in dollars.
2. **Ensemble Models**: Compare Balanced Logistic Regression against tree-based ensembles (such as Balanced Random Forest or LightGBM with `is_unbalance=True`).
3. **Real-Time Streaming Integration**: Build a live event streaming ingestion pipeline using Apache Kafka and FastAPI to simulate real-time sub-100ms transaction scoring.
