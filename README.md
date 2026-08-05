# SMS Spam Classifier — NumPy vs. scikit-learn

A spam classifier built on the **SMS Spam Collection** dataset, using **logistic regression implemented from scratch in NumPy** and benchmarked against **scikit-learn** to verify the hand-written math. The from-scratch model matches sklearn to within ~0.5% on every metric.

---

## What's Inside

- **From-scratch logistic regression** — sigmoid, binary cross-entropy (log loss), gradients, and gradient descent, all written by hand in NumPy
- **scikit-learn benchmark** — the same model trained with sklearn to validate the from-scratch implementation
- **Data cleaning** — encoding fixes, junk-column removal, label encoding (`ham`→0 / `spam`→1), de-duplication
- **Exploratory Data Analysis** — class-imbalance and message-length analysis by class
- **Hand-engineered text features** — message length, exclamation count, digit count, capital ratio, and a trigger-word flag
- **Leak-free preprocessing** — train/test split performed *before* standardized scaling
- **Evaluation suite** — accuracy, precision, recall, F1, confusion matrix, and ROC/AUC curves
- **Live prediction** — a `classify_message()` function that scores raw text as spam/ham with a confidence score

---

## Results

Trained on 4,135 messages, evaluated on 1,034 held-out messages:

| Metric    | From-Scratch (NumPy) | scikit-learn |
|-----------|:--------------------:|:------------:|
| Accuracy  | 0.9768               | 0.9758       |
| Precision | 0.9652               | 0.9569       |
| Recall    | 0.8473               | 0.8473       |
| F1        | 0.9024               | 0.8988       |

The two implementations agree to within a fraction of a percent on every metric (with identical recall), confirming the hand-written logistic regression is mathematically correct.

### Confusion Matrices

Both models produce nearly identical results — catching 111 of 131 spam messages while raising only 4–5 false alarms out of 903 ham messages.

![Confusion matrices for the from-scratch and scikit-learn models](images/confusion_matrices.png)

### ROC Curve

The ROC curves for both models sit almost exactly on top of each other, far above the random baseline, with AUC ≈ 0.98.

![ROC curve comparing the from-scratch and scikit-learn models](images/roc_curve.png)

### Live Prediction Examples

| Message | Prediction |
|---|---|
| "WINNER!! You have won a FREE prize of $1000. Click here NOW to claim!!!" | SPAM (89.4%) |
| "Congratulations! Call 09061701461 to claim your urgent cash reward" | SPAM (97.9%) |
| "Hey, are we still meeting for lunch tomorrow?" | HAM (98.6%) |
| "Ok sounds good, see you then" | HAM (98.7%) |

---

## Dataset

The **SMS Spam Collection** dataset (`data/spam.csv`, `latin-1` encoded): 5,572 labeled SMS messages. After cleaning (removing 403 duplicates), 5,169 messages remain — **4,516 ham / 653 spam** (~13% spam, a strongly imbalanced dataset).

---

## Pipeline

The full workflow lives in `notebooks/spam_classifier.ipynb`, structured in eight stages:

1. **Data Loading & Cleaning** — load, drop junk columns, encode labels, de-duplicate
2. **Exploratory Data Analysis** — visualize imbalance and length distributions
3. **Feature Engineering** — build five interpretable numerical features from raw text
4. **Train/Test Split, Then Scale** — stratified 80/20 split, then `StandardScaler` (fit on train only)
5. **Logistic Regression From Scratch** — sigmoid, cost, gradients, gradient descent in NumPy
6. **scikit-learn Replication** — benchmark against `LogisticRegression`
7. **Evaluation** — confusion matrix, ROC/AUC, metric comparison, probability distributions
8. **Live Prediction Function** — classify new, raw messages end-to-end

---

## Project Structure

```
SpamClassifier_NumPy-vs-Sklearn/
├── data/
│   └── spam.csv                     # SMS Spam Collection dataset
├── docs/
│   ├── PRD_SpamClassifier.md        # Project requirements document
│   └── PROJECT_REPORT.md            # Detailed stage-by-stage write-up
├── images/                          # Rendered figures used in this README
├── notebooks/
│   └── spam_classifier.ipynb        # Full pipeline (stages 1–8)
├── scripts/
│   └── generate_figures.py          # Reproduces the confusion matrix + ROC figures
├── requirements.txt
└── README.md
```

---

## Tech Stack

**NumPy** · **pandas** · **matplotlib** · **seaborn** · **scikit-learn** · **Jupyter**

---

## Learn More

For a complete, stage-by-stage breakdown — including the exact code, the reasoning behind each decision, every bug encountered (and its fix), and ideas for improving accuracy — see [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md).
