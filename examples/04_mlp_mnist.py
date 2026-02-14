"""MLP on MNIST using nanograd — handwritten digit classification.

Proves nanograd can train a real model on a real dataset.
Uses torchvision only for data loading; all computation is nanograd.
"""

import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from nanograd import Tensor, nn
from nanograd.optim import Adam


def load_mnist(batch_size=128):
    """Load MNIST using torchvision, return numpy batches."""
    from torchvision import datasets, transforms
    train = datasets.MNIST("data", train=True, download=True,
                           transform=transforms.ToTensor())
    test = datasets.MNIST("data", train=False, transform=transforms.ToTensor())

    def to_batches(dataset, bs):
        X = dataset.data.numpy().astype(np.float32).reshape(-1, 784) / 255.0
        y = dataset.targets.numpy()
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        batches = []
        for i in range(0, len(X) - bs, bs):
            idx = indices[i:i + bs]
            batches.append((X[idx], y[idx]))
        return batches

    return to_batches(train, batch_size), to_batches(test, batch_size)


def main():
    np.random.seed(42)
    num_epochs = 5
    batch_size = 128

    print("  Loading MNIST...")
    train_batches, test_batches = load_mnist(batch_size)
    print(f"  Train: {len(train_batches)} batches, Test: {len(test_batches)} batches")

    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)

    num_params = sum(p.data.size for p in model.parameters())
    print(f"  Parameters: {num_params:,}")

    losses_per_epoch = []
    accs = []

    for epoch in range(num_epochs):
        start = time.time()
        epoch_loss = 0
        np.random.shuffle(train_batches)

        for X_np, y_np in train_batches:
            logits = model(Tensor(X_np))
            loss = criterion(logits, y_np)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_batches)
        losses_per_epoch.append(avg_loss)

        # Evaluate
        correct = total = 0
        for X_np, y_np in test_batches:
            logits = model(Tensor(X_np))
            preds = logits.data.argmax(axis=1)
            correct += (preds == y_np).sum()
            total += len(y_np)
        acc = correct / total
        accs.append(acc)
        elapsed = time.time() - start
        print(f"  Epoch {epoch+1}/{num_epochs}  Loss: {avg_loss:.4f}  "
              f"Test Acc: {acc:.4f}  ({elapsed:.1f}s)")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("nanograd — MLP on MNIST", fontsize=14)

    ax1.plot(losses_per_epoch, "o-", color="steelblue", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(accs, "o-", color="coral", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Test Accuracy (final: {accs[-1]:.1%})")
    ax2.set_ylim(0.8, 1.0)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("assets/04_mlp_mnist.png", dpi=150)
    plt.close(fig)
    print("  Plot saved → assets/04_mlp_mnist.png")


if __name__ == "__main__":
    main()
