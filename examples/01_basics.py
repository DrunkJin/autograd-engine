"""Basic autograd demonstration — how nanograd tracks gradients."""

import sys
sys.path.insert(0, ".")
from nanograd import Tensor


def main():
    print("=" * 50)
    print("  nanograd — Autograd Basics")
    print("=" * 50)

    # 1. Simple gradient: f(x) = x^2, df/dx = 2x
    print("\n1. Scalar gradient: f(x) = x², x = 3.0")
    x = Tensor([3.0], requires_grad=True)
    f = x ** 2
    f.backward()
    print(f"   f(x) = {f.item():.1f}")
    print(f"   df/dx = {x.grad.item():.1f}  (expected: 6.0)")

    # 2. Chain rule: f(x) = (2x + 1)^3
    print("\n2. Chain rule: f(x) = (2x + 1)³, x = 1.0")
    x = Tensor([1.0], requires_grad=True)
    f = (2 * x + 1) ** 3
    f.backward()
    print(f"   f(x) = {f.item():.1f}")
    print(f"   df/dx = {x.grad.item():.1f}  (expected: 54.0)")

    # 3. Multi-variable: f(x, y) = x*y + sin(x) ≈ x*y + x (for small x)
    print("\n3. Multi-variable: f(x, y) = x²·y + y³, x=2, y=3")
    x = Tensor([2.0], requires_grad=True)
    y = Tensor([3.0], requires_grad=True)
    f = x ** 2 * y + y ** 3
    f.backward()
    print(f"   f = {f.item():.1f}")
    print(f"   df/dx = {x.grad.item():.1f}  (expected: 12.0 = 2·x·y)")
    print(f"   df/dy = {y.grad.item():.1f}  (expected: 31.0 = x² + 3y²)")

    # 4. Matrix operations
    print("\n4. Matrix gradient: f = sum(X @ W)")
    import numpy as np
    X = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
    W = Tensor(np.array([[0.5, -0.5], [1.0, 0.0]]), requires_grad=True)
    f = (X @ W).sum()
    f.backward()
    print(f"   X @ W =\n{(X @ W).data}")
    print(f"   df/dW =\n{W.grad}")
    print(f"   (expected: X^T @ ones =\n{X.data.T @ np.ones((2, 2))})")

    # 5. Neural network forward pass
    print("\n5. Mini neural network: Linear → ReLU → Linear → Loss")
    np.random.seed(42)
    x = Tensor(np.random.randn(4, 3).astype(np.float32))
    w1 = Tensor(np.random.randn(3, 5).astype(np.float32), requires_grad=True)
    b1 = Tensor(np.zeros(5, dtype=np.float32), requires_grad=True)
    w2 = Tensor(np.random.randn(5, 2).astype(np.float32), requires_grad=True)

    h = (x @ w1 + b1).relu()
    logits = h @ w2
    loss = (logits ** 2).mean()  # dummy MSE-like loss
    loss.backward()

    print(f"   Loss = {loss.item():.4f}")
    print(f"   w1.grad shape = {w1.grad.shape}, norm = {np.linalg.norm(w1.grad):.4f}")
    print(f"   b1.grad shape = {b1.grad.shape}, norm = {np.linalg.norm(b1.grad):.4f}")
    print(f"   w2.grad shape = {w2.grad.shape}, norm = {np.linalg.norm(w2.grad):.4f}")
    print(f"   All gradients computed via automatic differentiation!")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
