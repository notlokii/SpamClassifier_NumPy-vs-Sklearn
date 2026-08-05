# SMS Spam Classifier — Detailed Project Report

**Project:** `SpamClassifier_NumPy-vs-Sklearn`
**Goal:** Build an SMS spam classifier using **logistic regression**, implemented **twice** — once **from scratch with NumPy** and once with **scikit-learn** — then compare the two implementations head-to-head.
**Notebook:** `notebooks/spam_classifier.ipynb`
**Dataset:** `data/spam.csv` (the classic SMS Spam Collection, `latin-1` encoded)

This document is a full retrospective of the project: what each stage set out to do, the exact code that was written, the reasoning behind it, the outputs observed, and every setback encountered along the way (with the fixes).

---

## Table of Contents

1. [Project Objectives & Ground Rules](#1-project-objectives--ground-rules)
2. [Tech Stack & Environment](#2-tech-stack--environment)
3. [The Dataset](#3-the-dataset)
4. [Stage 1 — Data Loading & Cleaning](#stage-1--data-loading--cleaning)
5. [Stage 2 — Exploratory Data Analysis (EDA)](#stage-2--exploratory-data-analysis-eda)
6. [Stage 3 — Feature Engineering](#stage-3--feature-engineering)
7. [Stage 4 — Train/Test Split, Then Scale](#stage-4--traintest-split-then-scale)
8. [Stage 5 — Logistic Regression From Scratch (NumPy)](#stage-5--logistic-regression-from-scratch-numpy)
9. [Stage 6 — scikit-learn Replication](#stage-6--scikit-learn-replication)
10. [Stage 7 — Evaluation](#stage-7--evaluation)
11. [Stage 8 — Live Prediction Function](#stage-8--live-prediction-function)
12. [Consolidated Setbacks & Fixes](#12-consolidated-setbacks--fixes)
13. [Final Results](#13-final-results)
14. [Key Learnings](#14-key-learnings)
15. [What Different Data Could Have Made the Model More Accurate](#15-what-different-data-could-have-made-the-model-more-accurate)
16. [Known Limitations & Next Steps](#16-known-limitations--next-steps)

---

## 1. Project Objectives & Ground Rules

The project was structured as a **learning exercise**, not just a "get a model working" exercise. The core intent:

- Understand logistic regression deeply by implementing every piece by hand — sigmoid, the binary cross-entropy cost, the gradients, and the gradient descent loop.
- Use scikit-learn as a **benchmark** to confirm the from-scratch math is correct.
- Have every line of code explained, but with the learner writing the core implementation (especially Stage 5).

**Ground rule that shaped the whole project:** the assistant acted as a **tutor/debugger**, providing guidance, line-by-line explanations, and bug fixes — but the learner wrote the code, particularly the from-scratch ML core and the feature engineering.

---

## 2. Tech Stack & Environment

- **Language:** Python 3.14 (virtualenv at `venv/`)
- **Core libraries:** NumPy, pandas, matplotlib, seaborn, scikit-learn
- **Standard library:** `copy`, `math`, `re`

The full import block (Cell 0):

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import copy
import math
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, auc
import re

print("All imports working ✅")
```

---

## 3. The Dataset

The raw CSV (`data/spam.csv`) is `latin-1` encoded and messy:

- **5,572 rows, 5 columns**
- `v1` — the label (`ham` / `spam`)
- `v2` — the SMS message text
- `Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4` — almost entirely empty junk columns (only 50, 12, and 6 non-null values respectively)

Raw label distribution: **4,825 ham** vs **747 spam** — a heavily imbalanced dataset (~13% spam). This imbalance is a recurring theme throughout the project and directly motivates the choice of evaluation metrics in Stage 7.

---

## Stage 1 — Data Loading & Cleaning

**Goal:** Load the raw CSV, understand its structure, then clean it into a tidy two-column dataset (`label`, `message`) with numeric labels and no duplicates.

### 1a. Load & inspect

```python
df = pd.read_csv('../data/spam.csv', encoding='latin-1')
df.head()
df.shape        # (5572, 5)
df.info()
df.isnull().sum()
df['v1'].value_counts()   # ham 4825, spam 747
```

- `encoding='latin-1'` is **required** — the file contains non-UTF-8 bytes and the default UTF-8 read fails.
- `.info()` and `.isnull().sum()` revealed the three `Unnamed` columns were mostly `NaN` (5522 / 5560 / 5566 nulls out of 5572).

### 1b. Drop junk columns & rename

```python
df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace=True)
df.rename(columns={'v1': 'label', 'v2': 'message'}, inplace=True)
df.head()
```

### 1c. Convert labels to numeric

```python
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df.head()
```

Logistic regression needs a numeric target, so `ham → 0` and `spam → 1`.

### 1d. Remove duplicates

```python
df.duplicated().sum()          # 403 duplicate rows
df = df.drop_duplicates()
df.shape                        # (5169, 2)
```

### Stage 1 outcome

- **Before:** 5,572 rows × 5 columns
- **After:** 5,169 rows × 2 columns (403 duplicates removed)
- **Cleaned class distribution:** 4,516 ham / 653 spam
- No nulls remaining in `label` or `message`.

---

## Stage 2 — Exploratory Data Analysis (EDA)

**Goal:** Understand the data visually before modeling — quantify the class imbalance and check whether simple text properties (like length) separate spam from ham.

### 2a. Class imbalance bar chart

```python
sns.countplot(x='label', data=df)
plt.title('Ham(Left) vs Spam(Right) Imbalance')
plt.xlabel('Label')
plt.ylabel('Count')
plt.show()
```

Confirmed the strong imbalance visually (4,516 vs 653).

### 2b. Message length distribution by class

```python
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x=df['message'].str.len(), hue='label', bins=50)
plt.title('Message Length Distribution')
plt.legend(title='Label', labels=['Spam', 'Ham'])
plt.xlabel('Message Length')
plt.ylabel('Count')
plt.show()
```

### 2c. Average length per class

```python
df.groupby('label')['message'].apply(lambda m: m.str.len().mean())
# label 0 (ham):  70.46
# label 1 (spam): 137.89
```

**Spam messages are nearly twice as long on average** — a strong signal that message length will be a useful feature.

### 2d. Extra discriminative-power check (beyond the PRD)

```python
df.groupby('label').apply(lambda g: pd.Series({
    'avg_length': g['message'].str.len().mean(),
    'avg_exclamations': g['message'].str.count('!').mean(),
    'avg_digits': g['message'].str.count(r'\d').mean(),
}))
```

| label | avg_length | avg_exclamations | avg_digits |
|-------|-----------:|-----------------:|-----------:|
| ham (0)  | 70.46  | 0.17 | 0.29  |
| spam (1) | 137.89 | 0.69 | **15.45** |

The standout finding: **spam contains ~15 digits on average vs ~0.3 for ham** (phone numbers, prize amounts, short codes). This basically guaranteed `digit_count` would be a powerful feature, and it directly informed the Stage 3 feature set.

---

## Stage 3 — Feature Engineering

**Goal:** Turn raw text into a small set of hand-crafted numerical features that a logistic regression model can consume. (No TF-IDF / bag-of-words — deliberately kept to interpretable, hand-built features.)

### 3a. Length, exclamation, and digit counts

```python
df['message_length']   = df['message'].str.len()
df['exclamation_count'] = df['message'].str.count('!')
df['digit_count']      = df['message'].str.count(r'\d')
```

### 3b. Capital ratio

```python
uppercase_count = df['message'].str.count(r'[A-Z]')
letter_count    = df['message'].str.count(r'[A-Za-z]')
df['capital_ratio'] = uppercase_count / letter_count
df['capital_ratio'] = df['capital_ratio'].fillna(0)
```

The `.fillna(0)` handles the **divide-by-zero** case (messages with no letters produce `NaN`), which would otherwise poison training.

### 3c. Trigger-word flag

```python
trigger_words = ['free', 'win', 'winner', 'prize', 'urgent', 'click', 'cash', 'offer']
pattern = r'\b(?:' + '|'.join(trigger_words) + r')\b'
df['has_trigger_word'] = df['message'].str.contains(pattern, case=False, regex=True).astype(int)
```

- `\b...\b` are word boundaries so `"win"` matches the word *win* but not *"window"*.
- `(?:...)` is a **non-capturing group** — see [Setback #1](#12-consolidated-setbacks--fixes) for why this specific detail mattered.

### 3d. Assemble the feature matrix

```python
feature_columns = ['message_length', 'exclamation_count', 'digit_count', 'capital_ratio', 'has_trigger_word']
X = df[feature_columns]
y = df['label']
X.head()
X.describe()
```

### Stage 3 outcome — feature summary (`X.describe()`)

| feature | mean | std | min | max |
|---|---:|---:|---:|---:|
| message_length | 78.98 | 58.24 | 2 | 910 |
| exclamation_count | 0.24 | 0.67 | 0 | 11 |
| digit_count | 2.21 | 6.03 | 0 | 47 |
| capital_ratio | 0.088 | 0.151 | 0 | 1 |
| has_trigger_word | 0.078 | 0.268 | 0 | 1 |

The wildly different scales here (length in the tens/hundreds vs. ratios between 0 and 1) are exactly why **feature scaling is required** in Stage 4.

---

## Stage 4 — Train/Test Split, Then Scale

**Goal:** Split into train/test sets *first*, then scale — in that order — to avoid data leakage.

### 4a. Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=67, stratify=y
)
y_train_np = y_train.to_numpy()
X_train.shape, X_test.shape, y_train.shape, y_test.shape
# ((4135, 5), (1034, 5), (4135,), (1034,))
```

- `test_size=0.2` → 4,135 train / 1,034 test.
- `random_state=67` → reproducible splits.
- `stratify=y` → preserves the ~13% spam ratio in **both** splits. Verified:
  - Train: 87.38% ham / 12.62% spam
  - Test: 87.33% ham / 12.67% spam
- `y_train_np = y_train.to_numpy()` — created here proactively, and it turned out to be **essential** for Stage 5 (see [Setback #3](#12-consolidated-setbacks--fixes)).

### 4b. Scale

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
X_train_scaled.shape, X_test_scaled.shape
```

**Critical anti-leakage detail:** `fit_transform` on train (learns mean/std from training data only), then `transform` on test (reuses the training statistics). Never `fit` on the test set.

Verification confirmed the scaling worked — training features now have mean ≈ 0 and std = 1:

```
mean ≈ [-7.2e-17, -4.6e-17, -4.1e-17, -5.6e-17,  3.95e-17]   # effectively 0
std  =  [1., 1., 1., 1., 1.]
```

---

## Stage 5 — Logistic Regression From Scratch (NumPy)

**Goal (the heart of the project):** Implement logistic regression end-to-end with only NumPy. This stage was written by the learner.

### 5a. Sigmoid & hypothesis

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(X, w, b):
    z = X @ w + b
    return sigmoid(z)
```

- `sigmoid` squashes any real number into (0, 1) → interpretable as a probability.
- `predict` computes the linear combination `X·w + b` (the `@` operator is matrix multiplication) then passes it through the sigmoid.

### 5b. Cost function (binary cross-entropy)

```python
def compute_cost(X, y, w, b):
    m = X.shape[0]
    cost = 0
    for i in range(m):
        f_wb = predict(X[i], w, b)
        cost += (-y[i] * np.log(f_wb) - (1-y[i]) * np.log(1-f_wb))
    cost = cost / m
    return cost
```

**Sanity check:** with `w = zeros` and `b = 0`, the cost came out to **0.6931**, which is exactly `ln(2)` — the theoretically expected loss when the model predicts 0.5 for everything. This confirmed the cost function was correct.

### 5c. Gradients

```python
def compute_gradient(X, y, w, b):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.
    for i in range(m):
        f_wb = predict(X[i], w, b)
        error = f_wb - y[i]
        for j in range(n):
            dj_dw[j] += error * X[i, j]
        dj_db += error
    dj_dw = dj_dw / m
    dj_db = dj_db / m
    return dj_dw, dj_db
```

The gradient of the cost w.r.t. each weight is the average of `(prediction - actual) * feature_value`. `error = f_wb - y[i]` is the prediction error that drives the update.

### 5d. Gradient descent loop

```python
def gradient_descent(X, y, w, b, alpha, num_iters):
    m = X.shape[0]
    w = copy.deepcopy(w)
    cost_function_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        if i < 100000:
            cost_function_history.append(compute_cost(X, y, w, b))
        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4d}: Cost {cost_function_history[-1]:0.2e}")
    return w, b, cost_function_history
```

- `copy.deepcopy(w)` avoids mutating the caller's initial weights.
- `cost_function_history` records the cost each iteration so convergence can be plotted.

### 5e. Run training

```python
initial_w = np.zeros(X_train_scaled.shape[1])
initial_b = 0.
w_final, b_final, cost_history = gradient_descent(
    X_train_scaled, y_train_np, initial_w, initial_b, 0.1, 1000
)
```

Learning rate `alpha = 0.1`, `1000` iterations. Observed convergence:

```
Iteration    0: Cost 6.66e-01
Iteration  100: Cost 1.63e-01
...
```

The cost dropped sharply and then flattened — healthy convergence with no divergence, confirming `alpha = 0.1` was a good choice.

### 5f. Cost convergence plot

```python
plt.figure(figsize=(8, 5))
plt.plot(cost_history)
plt.title('Cost vs. Iteration — Gradient Descent (from scratch)')
plt.xlabel('Iteration')
plt.ylabel('Cost (binary cross-entropy)')
plt.grid(True)
plt.show()
```

### 5g. Predictions & metrics (from-scratch model)

```python
y_pred = predict(X_test_scaled, w_final, b_final)
y_pred = (y_pred >= 0.5).astype(int)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
```

**From-scratch results:**

| Metric | Value |
|---|---:|
| Accuracy | 0.9768 |
| Precision | 0.9652 |
| Recall | 0.8473 |
| F1 | 0.9024 |

**Metric interpretation (in this spam context):**
- **Accuracy (97.68%)** — overall correctness, but somewhat inflated by the ham-heavy imbalance.
- **Precision (96.52%)** — of messages flagged spam, 96.5% really were spam → very few false alarms (important: you don't want real messages hidden).
- **Recall (84.73%)** — of all actual spam, 84.7% was caught → ~15% of spam slipped through.
- **F1 (90.24%)** — the harmonic mean balancing precision and recall; the most honest single number for an imbalanced problem like this.

---

## Stage 6 — scikit-learn Replication

**Goal:** Train the same model with scikit-learn on identical data and confirm the from-scratch math matches a battle-tested library.

```python
sk_model = LogisticRegression()
sk_model.fit(X_train_scaled, y_train_np)

y_pred_sk = sk_model.predict(X_test_scaled)

sk_accuracy  = accuracy_score(y_test, y_pred_sk)
sk_precision = precision_score(y_test, y_pred_sk)
sk_recall    = recall_score(y_test, y_pred_sk)
sk_f1        = f1_score(y_test, y_pred_sk)
```

**scikit-learn results:**

| Metric | Value |
|---|---:|
| Accuracy | 0.9758 |
| Precision | 0.9569 |
| Recall | 0.8473 |
| F1 | 0.8988 |

The two implementations landed **within ~0.5% of each other on every metric**, with **identical recall (0.8473)**. This is the key validation moment of the whole project: the hand-written NumPy logistic regression is mathematically correct. (The from-scratch model even edged out sklearn very slightly here, which is just a small difference in optimizer/regularization defaults — sklearn applies L2 regularization by default, the from-scratch version does not.)

---

## Stage 7 — Evaluation

**Goal:** Go beyond single numbers with visual, threshold-aware diagnostics.

### 7a. Confusion matrix (from-scratch model)

```python
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham (0)', 'Spam (1)'],
            yticklabels=['Ham (0)', 'Spam (1)'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix — From-Scratch Model')
plt.show()
```

Breaks the results into true/false positives and negatives — showing exactly where the ~15% missed spam (false negatives) lands.

### 7b. ROC curve + AUC (both models)

```python
y_scores_scratch = predict(X_test_scaled, w_final, b_final)
y_scores_sk      = sk_model.predict_proba(X_test_scaled)[:, 1]

fpr_s, tpr_s, _ = roc_curve(y_test, y_scores_scratch)
fpr_k, tpr_k, _ = roc_curve(y_test, y_scores_sk)
auc_s = auc(fpr_s, tpr_s)
auc_k = auc(fpr_k, tpr_k)

plt.figure(figsize=(8, 6))
plt.plot(fpr_s, tpr_s, label=f'From-scratch (AUC = {auc_s:.4f})')
plt.plot(fpr_k, tpr_k, label=f'sklearn (AUC = {auc_k:.4f})', linestyle='--')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random (AUC = 0.5)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — From-Scratch vs sklearn')
plt.legend()
plt.grid(True)
plt.show()
```

Plots both models' ROC curves on the same axes against the random-baseline diagonal — a threshold-independent view of ranking quality. The two curves sit essentially on top of each other, reinforcing the Stage 6 conclusion.

### 7c. Metric comparison bar chart

```python
metric_names   = ['Accuracy', 'Precision', 'Recall', 'F1']
scratch_scores = [accuracy, precision, recall, f1]
sk_scores      = [sk_accuracy, sk_precision, sk_recall, sk_f1]

x = np.arange(len(metric_names))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(x - width/2, scratch_scores, width, label='From-scratch')
plt.bar(x + width/2, sk_scores, width, label='sklearn')
plt.xticks(x, metric_names)
plt.ylim(0.8, 1.0)
plt.ylabel('Score')
plt.title('From-Scratch vs sklearn — Metric Comparison')
plt.legend()
plt.show()
```

`plt.ylim(0.8, 1.0)` zooms into the top of the range so the tiny differences between the two implementations are actually visible.

### 7d. Predicted probability distribution by true class

```python
y_test_arr = y_test.to_numpy()

plt.figure(figsize=(9, 5))
plt.hist(y_scores_scratch[y_test_arr == 0], bins=30, alpha=0.6, label='Actual Ham')
plt.hist(y_scores_scratch[y_test_arr == 1], bins=30, alpha=0.6, label='Actual Spam')
plt.axvline(0.5, color='k', linestyle='--', label='Threshold = 0.5')
plt.xlabel('Predicted probability of spam')
plt.ylabel('Count')
plt.title('Predicted Probability Distribution by True Class')
plt.legend()
plt.show()
```

Shows how confidently the model separates the two classes. Ham clusters near probability 0, spam near 1, with the 0.5 decision threshold drawn in — the messages straddling 0.5 are the borderline/misclassified ones. `y_test.to_numpy()` was needed here so boolean-mask indexing (`y_scores_scratch[y_test_arr == 0]`) works positionally.

---

## Stage 8 — Live Prediction Function

**Goal:** Wrap the trained from-scratch model into a function that classifies **new, raw text** end-to-end — recomputing features, scaling with the already-fitted scaler, and predicting.

### Final function

```python
def classify_message(message):
    message_length   = len(message)
    exclamation_count = message.count('!')
    digit_count      = sum(c.isdigit() for c in message)
    capital_ratio    = sum(c.isupper() for c in message) / len(message)
    has_trigger_word = 1 if any(word in message.lower() for word in trigger_words) else 0
    features = [message_length, exclamation_count, digit_count, capital_ratio, has_trigger_word]
    features_2d = pd.DataFrame([features], columns=feature_columns)

    features_scaled = scaler.transform(features_2d)
    prob = predict(features_scaled, w_final, b_final)[0]

    if prob >= 0.5:
        print(f"SPAM ({prob * 100:.1f}% confidence)")
    else:
        print(f"HAM ({(1 - prob) * 100:.1f}% confidence)")
```

**Key design points:**
- Features are recomputed from a **plain Python string** (no pandas `.str` accessor available), reusing the Stage 3 logic in pure Python.
- `features_2d` is built as a **one-row `DataFrame` with `feature_columns`** so the scaler receives the same named columns it was fitted on — this silences the "valid feature names" warning (see [Setback #5](#12-consolidated-setbacks--fixes)).
- `scaler.transform` (not `fit_transform`) reuses the training statistics — same anti-leakage discipline as Stage 4.

### Live test results

```python
classify_message("WINNER!! You have won a FREE prize of $1000. Click here NOW to claim!!!")
classify_message("Congratulations! Call 09061701461 to claim your urgent cash reward")
classify_message("Hey, are we still meeting for lunch tomorrow?")
classify_message("Ok sounds good, see you then")
```

| Message | Prediction |
|---|---|
| "WINNER!! You have won a FREE prize of $1000. Click here NOW to claim!!!" | **SPAM (89.4%)** |
| "Congratulations! Call 09061701461 to claim your urgent cash reward" | **SPAM (97.9%)** |
| "Hey, are we still meeting for lunch tomorrow?" | **HAM (98.6%)** |
| "Ok sounds good, see you then" | **HAM (98.7%)** |

All four classified correctly with high confidence — the from-scratch model generalizes to genuinely unseen text.

---

## 12. Consolidated Setbacks & Fixes

This project hit five notable bugs. Each is documented here with the root cause and fix, because the debugging was a major part of the learning.

### Setback #1 — `UserWarning`: regex match groups (Stage 3)

- **Symptom:** `UserWarning: This pattern is interpreted as a regular expression, and has match groups.` when building `has_trigger_word`.
- **Root cause:** The pattern used a **capturing group** `(...)`, but `str.contains` only wants a boolean match, not extracted groups.
- **Fix:** Switch to a **non-capturing group**: `r'\b(?:' + '|'.join(trigger_words) + r')\b'` (added `?:`).

### Setback #2 — `IndexError: tuple index out of range` (Stage 5)

- **Symptom:** Gradient descent crashed with an `IndexError`, and the traceback pointed at an old cell number (`In[28]`) that didn't match the visible code.
- **Root cause:** A **stale Jupyter kernel state** — an earlier, buggy version of `predict` (that recursively sliced `X`) was still living in the kernel's memory even though the notebook cell had been edited.
- **Fix:** **Restart the kernel and run all cells top-to-bottom** to clear stale definitions. (Lesson: when a traceback references a cell number that doesn't match what you see, suspect stale kernel state.)

### Setback #3 — `KeyError: 5` (Stage 5)

- **Symptom:** The loop-based `compute_cost` crashed on `y[i]` with `KeyError: 5`.
- **Root cause:** `y_train` was a **pandas Series**, whose index was the *shuffled original DataFrame indices* (e.g. 1031, 4816, ...), not 0..m-1. So `y[5]` did **label** lookup for label `5`, which didn't exist. Loops need **positional** indexing.
- **Fix:** Convert to a NumPy array once — `y_train_np = y_train.to_numpy()` — and pass that into the from-scratch functions so `y_train_np[i]` indexes positionally.

### Setback #4 — `NameError: name 'message_length' is not defined` (Stage 8)

- **Symptom:** `classify_message` crashed immediately on its first line.
- **Root cause:** The `features` list referenced **DataFrame column names** (`message_length`, etc.) as if they were variables. Those names only ever existed as columns of `df`, never as standalone Python variables inside the function.
- **Fix:** **Compute each feature from the `message` string** inside the function (using `len`, `.count`, `.isdigit`, `.isupper`, and a trigger-word check) before assembling the list.

### Setback #5 — `UserWarning`: valid feature names (Stage 8)

- **Symptom:** `UserWarning: X does not have valid feature names, but StandardScaler was fitted with feature names`.
- **Root cause:** The scaler was fitted on a **named DataFrame** (`X_train`) but was being called on a bare **NumPy array** — sklearn warns about the name mismatch (harmless, predictions were still correct).
- **Fix (chosen):** Pass a one-row `DataFrame` with the correct `feature_columns` — `pd.DataFrame([features], columns=feature_columns)` — so the names match what the scaler expects.

---

## 13. Final Results

| Metric | From-Scratch (NumPy) | scikit-learn | Δ |
|---|---:|---:|---:|
| Accuracy  | 0.9768 | 0.9758 | +0.0010 |
| Precision | 0.9652 | 0.9569 | +0.0083 |
| Recall    | 0.8473 | 0.8473 | 0.0000 |
| F1        | 0.9024 | 0.8988 | +0.0036 |

**Headline result:** the from-scratch NumPy logistic regression matches scikit-learn to within a fraction of a percent on every metric, with identical recall. The hand-written math is verified correct, and the model is a strong, interpretable spam classifier.

---

## 14. Key Learnings

- **Order of operations matters for leakage:** split *before* scaling; `fit` the scaler only on training data.
- **pandas vs NumPy indexing:** pandas Series use *label*-based `[]`; loops need *positional* access → convert with `.to_numpy()`. (Root cause of Setback #3.)
- **Jupyter kernel state is stateful and sneaky:** an edited cell doesn't update memory until it's re-run; mismatched cell numbers in tracebacks are the tell. (Setback #2.)
- **The `ln(2) ≈ 0.6931` sanity check** is a fast, reliable way to confirm a cost function is correct at initialization.
- **Metrics beyond accuracy are essential on imbalanced data** — precision, recall, F1, and the probability-distribution plot tell a much truer story than 97.7% accuracy alone.
- **Feature scaling** made gradient descent converge cleanly at `alpha = 0.1` despite features spanning wildly different ranges (length in hundreds vs. ratios in [0,1]).
- **Non-capturing groups `(?:...)`** are the right tool for alternation in a `str.contains` pattern. (Setback #1.)

---

## 15. What Different Data Could Have Made the Model More Accurate

The model ceiling is set less by the algorithm (from-scratch and sklearn agreed almost exactly) and more by **the data it was trained on**. Here's what a different or richer dataset could have changed:

### More data, and more balanced data
- **More spam examples.** The cleaned set has only **653 spam vs 4,516 ham** (~13%). With so few positive examples, the model has little to learn the *variety* of spam from — which is a big reason recall sits at 84.7%. A dataset with a larger and more diverse spam pool (or simply more total data) would likely lift recall the most.
- **A less imbalanced ratio.** Closer to a 50/50 (or at least 30/70) split — whether collected naturally or achieved via **oversampling spam / undersampling ham / SMOTE** — would give the decision boundary far more spam signal to fit, instead of being dominated by ham.

### Cleaner, less noisy labels and text
- **Verified labels.** Any mislabeled messages (spam marked ham or vice-versa) directly cap accuracy. Human-verified or multiply-annotated labels would remove that noise.
- **Consistent encoding.** The raw file is `latin-1` with stray characters (e.g. the `Ì_` seen in row 5568). Text that was uniformly UTF-8 and normalized (accents, emojis, unicode look-alikes handled) would make features like `capital_ratio` and length more reliable.
- **Fewer near-duplicates.** We dropped 403 exact duplicates, but *near*-duplicate templated spam can still bias the model toward a few phrasings. Deduping on similarity (not just exact match) would generalize better.

### Richer signal in the raw text itself
The five hand-crafted features throw away most of the message. Data captured with more structure — or features that mine more of it — would help:
- **The actual words.** A **bag-of-words / TF-IDF** representation (or n-grams) captures *which* words appear, not just counts. This is almost certainly the single biggest accuracy lever, because spam is defined by vocabulary ("verify", "account suspended", "congratulations"), not just length and digit counts.
- **URLs and links.** Spam is link-heavy; a raw "contains a URL" / "number of links" signal (available only if the source text preserves them) is highly discriminative.
- **Phone numbers and short codes.** `digit_count` already proved powerful (spam averaged ~15 digits vs ~0.3). A dedicated **phone-number / short-code pattern** feature would sharpen that further.
- **Currency and symbols.** Explicit `$`, `£`, `%`, and prize/amount patterns are strong spam tells that the current features only capture indirectly.
- **Metadata, if it existed.** SMS metadata such as **sender ID (short code vs personal number), send time, and message frequency** are extremely predictive in the real world but simply aren't present in this dataset. Collecting them would enable a much stronger model.

### Domain and recency
- **A modern, representative corpus.** This dataset is older; spam tactics evolve (phishing links, OTP scams, package-delivery fraud). Training on **recent, in-domain** messages would make the model accurate on the spam people actually receive today.
- **Language coverage.** The corpus is essentially English SMS shorthand. If the target users receive multilingual messages, training data covering those languages would prevent systematic misses.

**Bottom line:** the fastest accuracy gains here would come from (1) **more and more-balanced spam examples**, and (2) **using the words themselves via TF-IDF** rather than only five summary statistics — both are properties of the *data/representation*, not the learning algorithm.

---

## 16. Known Limitations & Next Steps

- **Feature set is small & hand-crafted.** Five interpretable features get to ~90% F1, but a TF-IDF / bag-of-words model would likely push recall higher.
- **Recall is the weakest metric (84.7%)** — ~15% of spam slips through. Options: lower the 0.5 decision threshold, add class weighting, or engineer more spam-indicative features (URLs, currency symbols, phone-number patterns).
- **Minor feature inconsistency to be aware of:** Stage 3's `capital_ratio` divides uppercase letters by **letter count**, while Stage 8's live version divides by **total character count** (`len(message)`). The values are close but not identical; aligning them would make live inference exactly match training-time features.
- **No regularization in the from-scratch model** (sklearn uses L2 by default) — adding an L2 term would be a natural extension and a good next learning exercise.
- **Definition of Done:** all eight pipeline stages are complete — data cleaning, EDA, feature engineering, leak-free split/scale, a verified from-scratch model, a sklearn benchmark, full evaluation, and a working live classifier.
