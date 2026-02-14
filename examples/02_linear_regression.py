"""Linear Regression using nanograd — learns y = 2x + 1."""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from nanograd import Tensor
from nanograd.optim import SGD


def main():
    np.random.seed(42)
    n = 200

    # Generate data
    X_np = np.random.randn(n, 1).astype(np.float32)
    y_np = (2 * X_np + 1 + 0.3 * np.random.randn(n, 1)).astype(np.float32)

    X = Tensor(X_np)
    y = Tensor(y_np)

    # Parameters
    w = Tensor(np.random.randn(1, 1).astype(np.float32), requires_grad=True)
    b = Tensor(np.zeros((1, 1), dtype=np.float32), requires_grad=True)

    optimizer = SGD([w, b], lr=0.1)
    losses = []

    for epoch in range(100):
        # Forward
        y_pred = X @ w + b
        diff = y_pred - y
        loss = (diff * diff).mean()

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}  Loss: {loss.item():.4f}  w: {w.data.item():.3f}  b: {b.data.item():.3f}")

    print(f"  Final: w = {w.data.item():.4f} (true: 2.0), b = {b.data.item():.4f} (true: 1.0)")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("nanograd — Linear Regression", fontsize=14)

    ax1.plot(losses, color="steelblue", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.scatter(X_np, y_np, alpha=0.4, s=10, label="Data")
    x_line = np.linspace(X_np.min(), X_np.max(), 100).reshape(-1, 1)
    y_line = x_line * w.data.item() + b.data.item()
    ax2.plot(x_line, y_line, color="red", linewidth=2,
             label=f"y = {w.data.item():.2f}x + {b.data.item():.2f}")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_title("Learned Fit")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("assets/02_linear_regression.png", dpi=150)
    plt.close(fig)
    print("  Plot saved → assets/02_linear_regression.png")


if __name__ == "__main__":
    main()
