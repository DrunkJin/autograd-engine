"""MLP on Moons Dataset using nanograd — 2D nonlinear classification."""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from nanograd import Tensor, nn
from nanograd.optim import Adam


def make_moons(n=500, noise=0.15, seed=42):
    rng = np.random.RandomState(seed)
    n_half = n // 2
    outer = np.linspace(0, np.pi, n_half)
    inner = np.linspace(0, np.pi, n_half)
    x1 = np.cos(outer) + rng.normal(0, noise, n_half)
    y1 = np.sin(outer) + rng.normal(0, noise, n_half)
    x2 = 1 - np.cos(inner) + rng.normal(0, noise, n_half)
    y2 = 1 - np.sin(inner) - 0.5 + rng.normal(0, noise, n_half)
    X = np.vstack([np.c_[x1, y1], np.c_[x2, y2]]).astype(np.float32)
    y = np.hstack([np.zeros(n_half), np.ones(n_half)]).astype(np.int64)
    return X, y


def main():
    X_np, y_np = make_moons(500)

    model = nn.Sequential(
        nn.Linear(2, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.01)

    losses = []
    for epoch in range(200):
        x = Tensor(X_np)
        logits = model(x)
        loss = criterion(logits, y_np)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 50 == 0:
            preds = logits.data.argmax(axis=1)
            acc = (preds == y_np).mean()
            print(f"  Epoch {epoch+1:3d}  Loss: {loss.item():.4f}  Acc: {acc:.3f}")

    # Final accuracy
    logits = model(Tensor(X_np))
    preds = logits.data.argmax(axis=1)
    acc = (preds == y_np).mean()
    print(f"  Final accuracy: {acc:.3f}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("nanograd — MLP on Moons", fontsize=14)

    ax1.plot(losses, color="steelblue", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    # Decision boundary
    x_min, x_max = X_np[:, 0].min() - 0.5, X_np[:, 0].max() + 0.5
    y_min, y_max = X_np[:, 1].min() - 0.5, X_np[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    zz = model(Tensor(grid)).data.argmax(axis=1).reshape(xx.shape)
    ax2.contourf(xx, yy, zz, levels=1, cmap="RdBu_r", alpha=0.3)
    ax2.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], c="blue", s=10, alpha=0.6, label="Class 0")
    ax2.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], c="red", s=10, alpha=0.6, label="Class 1")
    ax2.set_title(f"Decision Boundary (acc={acc:.1%})")
    ax2.legend()

    fig.tight_layout()
    fig.savefig("assets/03_mlp_moons.png", dpi=150)
    plt.close(fig)
    print("  Plot saved → assets/03_mlp_moons.png")


if __name__ == "__main__":
    main()
