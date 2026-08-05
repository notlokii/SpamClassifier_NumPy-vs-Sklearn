"""Reproduce the spam-classifier pipeline and render README figures.

Generates:
  images/confusion_matrices.png  - from-scratch vs sklearn, side by side
  images/roc_curve.png           - ROC/AUC for both models on one axis

Run from the project root:
    python scripts/generate_figures.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_PATH = os.path.join(ROOT, "data", "spam.csv")
IMG_DIR = os.path.join(ROOT, "images")
os.makedirs(IMG_DIR, exist_ok=True)


def load_and_clean():
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])
    df = df.rename(columns={"v1": "label", "v2": "message"})
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.drop_duplicates()
    return df


def engineer_features(df):
    df["message_length"] = df["message"].str.len()
    df["exclamation_count"] = df["message"].str.count("!")
    df["digit_count"] = df["message"].str.count(r"\d")
    uppercase_count = df["message"].str.count(r"[A-Z]")
    letter_count = df["message"].str.count(r"[A-Za-z]")
    df["capital_ratio"] = (uppercase_count / letter_count).fillna(0)
    trigger_words = ["free", "win", "winner", "prize", "urgent", "click", "cash", "offer"]
    pattern = r"\b(?:" + "|".join(trigger_words) + r")\b"
    df["has_trigger_word"] = df["message"].str.contains(pattern, case=False, regex=True).astype(int)
    return df


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def gradient_descent(X, y, w, b, alpha, num_iters):
    """Vectorized logistic-regression gradient descent (same math as the notebook)."""
    m = X.shape[0]
    for _ in range(num_iters):
        h = sigmoid(X @ w + b)
        error = h - y
        w = w - alpha * (X.T @ error) / m
        b = b - alpha * error.mean()
    return w, b


def main():
    feature_columns = [
        "message_length",
        "exclamation_count",
        "digit_count",
        "capital_ratio",
        "has_trigger_word",
    ]

    df = engineer_features(load_and_clean())
    X = df[feature_columns]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=67, stratify=y
    )
    y_train_np = y_train.to_numpy()
    y_test_np = y_test.to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # From-scratch model
    w = np.zeros(X_train_scaled.shape[1])
    b = 0.0
    w, b = gradient_descent(X_train_scaled, y_train_np, w, b, 0.1, 1000)
    scores_scratch = sigmoid(X_test_scaled @ w + b)
    pred_scratch = (scores_scratch >= 0.5).astype(int)

    # sklearn model
    sk_model = LogisticRegression()
    sk_model.fit(X_train_scaled, y_train_np)
    pred_sk = sk_model.predict(X_test_scaled)
    scores_sk = sk_model.predict_proba(X_test_scaled)[:, 1]

    labels = ["Ham (0)", "Spam (1)"]

    # --- Confusion matrices, side by side ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, preds, title in (
        (axes[0], pred_scratch, "From-Scratch (NumPy)"),
        (axes[1], pred_sk, "scikit-learn"),
    ):
        cm = confusion_matrix(y_test_np, preds)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=labels, yticklabels=labels, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {title}")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- ROC curves, both models ---
    fpr_s, tpr_s, _ = roc_curve(y_test_np, scores_scratch)
    fpr_k, tpr_k, _ = roc_curve(y_test_np, scores_sk)
    auc_s = auc(fpr_s, tpr_s)
    auc_k = auc(fpr_k, tpr_k)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_s, tpr_s, label=f"From-scratch (AUC = {auc_s:.4f})", linewidth=2)
    ax.plot(fpr_k, tpr_k, label=f"sklearn (AUC = {auc_k:.4f})", linestyle="--", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — From-Scratch vs sklearn")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "roc_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Saved figures to", IMG_DIR)
    print(f"  from-scratch AUC = {auc_s:.4f} | sklearn AUC = {auc_k:.4f}")


if __name__ == "__main__":
    main()
