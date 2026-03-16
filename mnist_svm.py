"""
MNIST handwritten digit classification using Support Vector Machine (SVM) with RBF kernel.
Evaluation: Accuracy, F1-Score, Log Loss, Confusion Matrix, Training Latency.
"""

import time
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    confusion_matrix,
    classification_report,
)

# Subsample for faster runs. None = full dataset (~59.5k train) — needed for ~90%+ accuracy.
# With 10k samples accuracy is typically ~85–88%; with full data RBF SVM often reaches 93–97%.
SAMPLE_SIZE = None


def load_mnist():
    """Load MNIST from OpenML and split into train/test."""
    import os
    data_home = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_home, exist_ok=True)
    print("Loading MNIST dataset...")
    X, y = fetch_openml(
        "mnist_784", version=1, return_X_y=True, as_frame=False,
        data_home=data_home, parser="liac-arff"
    )
    y = y.astype(np.int32)
    X = X.astype(np.float32) / 255.0
    if SAMPLE_SIZE is not None:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X), min(SAMPLE_SIZE, len(X)), replace=False)
        X, y = X[idx], y[idx]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def main():
    X_train, X_test, y_train, y_test = load_mnist()
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Scale features (helps SVM)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # SVM RBF: full data + scale-invariant gamma for 90%+ accuracy
    # gamma='scale' = 1/(n_features * Var(X)) — stable for high-dimensional data
    classifier = SVC(
        C=5.0,
        gamma="scale",
        kernel="rbf",
        random_state=42,
        probability=True,
    )

    # Training + measure latency
    print("\nTraining SVM...")
    start = time.perf_counter()
    classifier.fit(X_train, y_train)
    training_latency_sec = time.perf_counter() - start
    print(f"Training finished in {training_latency_sec:.2f} s")

    # Predictions
    y_pred = classifier.predict(X_test)
    y_proba = classifier.predict_proba(X_test)

    # One-hot for log loss (labels 0..9)
    n_classes = 10
    y_test_onehot = np.eye(n_classes)[y_test.astype(int)]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    try:
        log_loss_val = log_loss(y_test_onehot, y_proba)
    except Exception:
        log_loss_val = float("nan")
    cm = confusion_matrix(y_test, y_pred)

    # Report
    print("\n" + "=" * 60)
    print("EVALUATION METRICS — SVM (RBF kernel)")
    print("=" * 60)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"F1-Score (macro):  {f1_macro:.4f}")
    print(f"F1-Score (weighted): {f1_weighted:.4f}")
    print(f"Log Loss:          {log_loss_val:.4f}")
    print(f"Training Latency:  {training_latency_sec:.2f} s")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
