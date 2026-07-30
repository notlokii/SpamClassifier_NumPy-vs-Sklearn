# Project PRD: SMS Spam Classifier (NumPy-from-Scratch vs. sklearn)

## ⚠️ READ THIS FIRST — ROLE OF THE AI ASSISTANT

**Cursor (and any AI assistance in this repo) is a tutor and debugger, NOT an author.**

This project exists so I (the developer) can learn and internalize logistic regression, gradient descent, and a full ML pipeline as part of Andrew Ng's Machine Learning Specialization (Course 1 completed). The learning only happens if I write the code myself.

### Rules for AI assistance in this project:
1. **Do not write full functions, cells, or blocks of implementation code unprompted.** If asked "write the gradient descent loop," the correct response is to explain the math/logic, point to the relevant formula, and ask guiding questions — not to output working code.
2. **It is acceptable to help with:** syntax questions ("what's the pandas method to drop a column"), debugging errors I paste in (explain *why* it broke, not just the fix), boilerplate that carries no learning value (e.g., matplotlib figure sizing, standard imports), and reviewing code I've already written for correctness/style feedback.
3. **It is NOT acceptable to:** write the sigmoid function, the cost function, the gradient descent update rule, or the feature engineering logic for me — even if I get stuck or frustrated and ask directly. If I ask for this, remind me of this PRD and offer to explain the concept instead, or walk me through it with a simpler example/analogy.
4. **If I'm stuck for a while:** offer hints in increasing specificity (conceptual nudge → pseudocode → pointing to the specific line/formula) rather than jumping straight to the full solution.
5. **Never hallucinate library behavior, API signatures, or dataset structure.** If unsure about something (e.g., an sklearn parameter, a pandas method signature), say so explicitly rather than guessing — this project's dataset and stack are described in full detail below so there should be no need to guess.

---

## 1. Project Overview

**Goal:** Build a binary spam/ham classifier for SMS text messages. Implement logistic regression completely from scratch using only NumPy (no sklearn for the model itself), then replicate the same pipeline using sklearn's `LogisticRegression`, and compare the two side by side on accuracy and other metrics.

**Why this project exists:** Directly reinforces Course 1 (Supervised Learning: Regression and Classification) of Andrew Ng's ML Specialization. The from-scratch implementation is the core learning objective — the sklearn version exists only as a benchmark/comparison, not a shortcut.

**Dataset:** SMS Spam Collection Dataset (Kaggle: `uciml/sms-spam-collection-dataset`, originally from UCI ML Repository). Already downloaded to `data/spam.csv`.

**Dataset structure (know this — don't guess):**
- Raw CSV has 5 columns due to stray commas in the source text: `v1`, `v2`, `Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`
- `v1` = label (`ham` or `spam`)
- `v2` = the raw SMS message text
- `Unnamed: 2/3/4` = mostly empty/junk, artifacts of unescaped commas in a few message bodies — must be dropped
- Encoding: the file is **not** valid UTF-8 — must be read with `encoding='latin-1'` or it will throw a `UnicodeDecodeError`
- ~5,572 rows total
- Class distribution: approximately 87% ham / 13% spam (imbalanced — this matters for evaluation later, accuracy alone will be misleading)

---

## 2. Tech Stack

- Python 3.14 (venv at `venv/`)
- NumPy — for the from-scratch logistic regression implementation (required, no substitutes)
- pandas — data loading/cleaning
- matplotlib + seaborn — visualizations
- scikit-learn — used ONLY for: `train_test_split`, `StandardScaler`, `LogisticRegression` (comparison model), and evaluation metrics (`confusion_matrix`, `precision_score`, `recall_score`, `roc_curve`, `auc`). Sklearn must NOT be used to replace the from-scratch model itself.
- Jupyter Notebook (`notebooks/spam_classifier.ipynb`), run in Cursor with the `spamclassifier` venv kernel

---

## 3. Pipeline — Stages in Order

Each stage below should be its own clearly-marked section in the notebook (use Markdown header cells to separate them). Do not skip ahead — later stages depend on earlier ones being correct (e.g., you cannot scale features before splitting train/test, or you'll leak test data into the scaler).

### Stage 1 — Load and Clean Data
- Load `data/spam.csv` with `encoding='latin-1'`
- Drop the three junk `Unnamed:` columns
- Rename `v1` → `label`, `v2` → `message`
- Convert `label` to binary: `ham` → 0, `spam` → 1
- Check for and handle any null/duplicate rows
- **Important ordering note:** some feature-engineering steps in Stage 3 (capital-letter ratio, exclamation count) need the *original* unmodified message text. If a "cleaned" lowercase/punctuation-stripped version of the text is created via regex, store it as a **separate column** (e.g., `message_clean`) rather than overwriting `message`, so raw-text-dependent features aren't computed on already-stripped text.
- Sanity checks to run: `.shape`, `.head()`, `.info()`, `.isnull().sum()`, label distribution counts

### Stage 2 — Exploratory Data Analysis (EDA)
- Class imbalance bar chart (count of ham vs spam)
- Message length distribution: histogram of message character length, split/overlaid by class (spam vs ham) — this should visually show spam messages skew longer
- Optional: word count distribution, average message length per class printed as a summary stat
- Write 2–3 sentences interpreting what the plots show before moving to Stage 3

### Stage 3 — Feature Engineering
Hand-crafted numeric features (not bag-of-words/TF-IDF — that's out of scope for this project, which is focused on the from-scratch logistic regression mechanics, not NLP vectorization). Build these as new columns:
- `message_length` — character count of the message
- `exclamation_count` — count of `!` characters
- `capital_ratio` — ratio of uppercase letters to total letters in the message
- `digit_count` — count of numeric digits in the message
- Spam trigger word flags — binary (0/1) columns for presence of words like `free`, `win`, `winner`, `prize`, `urgent`, `click`, `cash`, `offer` (case-insensitive match). Can be one flag per word, or one combined "any trigger word present" flag, or both — my choice, but the reasoning should be documented in a markdown cell either way.
- End of this stage: assemble the final feature matrix `X` (all engineered numeric columns) and target vector `y` (the binary `label` column)

### Stage 4 — Train/Test Split, Then Scale
- **Order matters:** split first using `train_test_split` (suggest `test_size=0.2`, `random_state` set to a fixed value for reproducibility, and `stratify=y` given the class imbalance), THEN fit `StandardScaler` on the training set only, and use that fitted scaler to `.transform()` both train and test sets.
- Explicitly do NOT fit the scaler on the full dataset before splitting — this is a data leakage bug. If this order is ever violated during debugging, flag it.

### Stage 5 — Logistic Regression From Scratch (NumPy only)
This is the core learning-bearing section of the project. Implement, in this order:
1. **Sigmoid function**: `σ(z) = 1 / (1 + e^(-z))`
2. **Prediction/hypothesis function**: `z = X·w + b`, then apply sigmoid
3. **Cost function**: binary cross-entropy / log loss, averaged over all training examples
4. **Gradient computation**: partial derivatives of the cost function with respect to weights `w` and bias `b`
5. **Gradient descent loop**: iteratively update `w` and `b` using the gradients and a learning rate `α`, for a set number of iterations, storing the cost at each iteration in a list for later plotting
6. **Cost convergence plot**: plot cost vs. iteration number — should show a smooth, monotonically decreasing curve that flattens out. If it's noisy, diverging, or not flattening, that's a signal to tune the learning rate or iteration count — treat this as a debugging exercise, not something to route around.
7. Use the trained weights to generate predictions on the test set (probability output via sigmoid, then threshold at 0.5 for class labels)

**No sklearn imports anywhere in this section.** Pure NumPy only.

### Stage 6 — sklearn Replication
- Fit `sklearn.linear_model.LogisticRegression` on the same scaled training data
- Generate predictions on the same test set
- Compare accuracy of the from-scratch model vs. sklearn's model side by side (e.g., printed table or bar chart)
- If the two accuracies differ meaningfully, briefly note plausible reasons (e.g., sklearn's default L2 regularization, different solver/convergence criteria, iteration count differences) — this comparison is itself a learning moment, not just a formality

### Stage 7 — Evaluation
For both models (or at minimum the from-scratch model, with sklearn as a secondary comparison):
- Confusion matrix, visualized as a heatmap (seaborn)
- Precision and recall (explicitly discuss why these matter more than raw accuracy here, given the ~87/13 class imbalance)
- ROC curve plot
- AUC score

### Stage 8 — Live Prediction Function
Write a function that:
- Takes a raw string (a new, unseen SMS message) as input
- Runs it through the exact same feature engineering pipeline built in Stage 3 (same feature calculations, same trigger words)
- Scales the resulting feature vector using the **already-fitted** `StandardScaler` from Stage 4 (do not fit a new scaler here)
- Passes it through the from-scratch logistic regression model's sigmoid output
- Prints `"SPAM"` or `"HAM"` along with the predicted probability as a percentage (e.g., `"SPAM (94.2% confidence)"`)
- Test it manually with 3–5 example messages (a few obvious spam, a few obvious ham) to sanity check the whole pipeline end to end

---

## 4. Definition of Done

- [ ] All 8 stages present in the notebook as clearly separated, markdown-labeled sections
- [ ] Stage 5 (logistic regression) contains zero sklearn model-fitting calls — NumPy only
- [ ] Cost convergence plot shows a smooth decreasing curve
- [ ] Train/test split happens before scaling (verified, not just assumed)
- [ ] From-scratch vs. sklearn accuracy comparison is shown side by side with a brief written interpretation
- [ ] Confusion matrix, precision, recall, ROC/AUC all present with brief interpretation (not just plots with no commentary)
- [ ] Live prediction function works correctly on at least 3 manually tested example messages
- [ ] I (not Cursor) wrote the core algorithm code in Stage 5, with Cursor used only for debugging/explaining errors I hit along the way

---

## 5. Explicit Non-Goals (Out of Scope)

- No TF-IDF, bag-of-words, word embeddings, or any NLP vectorization — feature engineering is limited to the hand-crafted numeric features in Stage 3
- No regularization added to the from-scratch implementation (keep it to plain gradient descent — matches what's been covered in Course 1 so far)
- No hyperparameter tuning/grid search — pick reasonable values for learning rate and iterations, note them, move on
- No deployment, API, or UI — this is a notebook-based learning project
