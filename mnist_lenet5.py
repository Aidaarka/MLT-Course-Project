"""
MNIST handwritten digit classification using LeNet-5 CNN (PyTorch).
Evaluation: Accuracy, F1-Score, Log Loss, Confusion Matrix, Training Latency.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    confusion_matrix,
    classification_report,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 5
BATCH_SIZE = 64


class LeNet5(nn.Module):
    """LeNet-5: 28x28 input (MNIST), adapted from original 32x32."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),  # 28 -> 28
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(6, 16, kernel_size=5),  # 14 -> 10
            nn.ReLU(),
            nn.MaxPool2d(2),  # 10 -> 5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_mnist():
    """Load MNIST via torchvision."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, test_loader


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()


def evaluate(model, loader):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            logits = model(X)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.numpy())
    y_pred = np.concatenate(all_preds)
    y_proba = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    return y_true, y_pred, y_proba


def main():
    print(f"Using device: {DEVICE}")
    train_loader, test_loader = load_mnist()

    model = LeNet5(num_classes=10).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Training + latency
    print("\nTraining LeNet-5...")
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model, train_loader, criterion, optimizer)
        print(f"  Epoch {epoch}/{EPOCHS} done")
    training_latency_sec = time.perf_counter() - start
    print(f"Training finished in {training_latency_sec:.2f} s")

    y_test, y_pred, y_proba = evaluate(model, test_loader)

    n_classes = 10
    y_test_onehot = np.eye(n_classes)[y_test.astype(int)]

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    log_loss_val = log_loss(y_test_onehot, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("EVALUATION METRICS — LeNet-5 CNN")
    print("=" * 60)
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"F1-Score (macro):   {f1_macro:.4f}")
    print(f"F1-Score (weighted): {f1_weighted:.4f}")
    print(f"Log Loss:           {log_loss_val:.4f}")
    print(f"Training Latency:   {training_latency_sec:.2f} s")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
