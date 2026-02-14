"""Gradient correctness tests — numerical gradient checking (float64)."""

import sys
import numpy as np

sys.path.insert(0, ".")
from nanograd.tensor import Tensor


def numerical_grad(f, x, eps=1e-5):
    """Central differences for numerical gradient."""
    grad = np.zeros_like(x.data)
    it = np.nditer(x.data, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        old = float(x.data[idx])
        x.data[idx] = old + eps
        fp = f().data.item()
        x.data[idx] = old - eps
        fm = f().data.item()
        x.data[idx] = old
        grad[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad


def t64(*shape):
    """Create float64 tensor for precise gradient checking."""
    return Tensor(np.random.randn(*shape).astype(np.float64), requires_grad=True)


def check(name, f, *tensors, atol=1e-5):
    for t in tensors:
        t.zero_grad()
    out = f()
    out.backward()

    ok = True
    for i, t in enumerate(tensors):
        num = numerical_grad(f, t)
        if not np.allclose(t.grad, num, atol=atol):
            max_diff = np.max(np.abs(t.grad - num))
            print(f"  FAIL {name} [tensor {i}]  max_diff={max_diff:.6e}")
            print(f"    analytic: {t.grad.ravel()[:5]}")
            print(f"    numerical: {num.ravel()[:5]}")
            ok = False
    if ok:
        print(f"  PASS {name}")
    return ok


def main():
    np.random.seed(42)
    passed = total = 0

    a = t64(3, 4)
    b = t64(3, 4)

    tests = [
        ("add",       lambda: (a + b).sum()),
        ("sub",       lambda: (a - b).sum()),
        ("mul",       lambda: (a * b).sum()),
        ("div",       lambda: (a / (b * b + 2)).sum()),
        ("pow",       lambda: (a ** 3).sum()),
        ("neg",       lambda: (-a).sum()),
    ]
    for name, f in tests:
        total += 1
        passed += check(name, f, a, b) if "add" in name or "sub" in name or "mul" in name or "div" in name else check(name, f, a)

    # Broadcasting
    c = t64(1, 4)
    total += 1; passed += check("broadcast_add", lambda: (a + c).sum(), a, c)
    total += 1; passed += check("broadcast_mul", lambda: (a * c).sum(), a, c)

    # Matmul
    x = t64(3, 5)
    w = t64(5, 4)
    total += 1; passed += check("matmul", lambda: (x @ w).sum(), x, w)

    # Reductions
    total += 1; passed += check("sum", lambda: a.sum(), a)
    total += 1; passed += check("mean", lambda: a.mean(), a)
    total += 1; passed += check("sum_axis", lambda: a.sum(axis=1).sum(), a)

    # Activations
    total += 1; passed += check("relu", lambda: a.relu().sum(), a)
    total += 1; passed += check("sigmoid", lambda: a.sigmoid().sum(), a)
    total += 1; passed += check("tanh", lambda: a.tanh().sum(), a)
    total += 1; passed += check("exp", lambda: (a * 0.3).exp().sum(), a)
    total += 1; passed += check("log", lambda: (a * a + 1).log().sum(), a)

    # Log-softmax
    total += 1; passed += check("log_softmax", lambda: a.log_softmax(axis=-1).sum(), a)

    # Reshape / Transpose
    total += 1; passed += check("reshape", lambda: a.reshape(12).sum(), a)
    total += 1; passed += check("transpose", lambda: a.transpose().sum(), a)

    # Composite: linear layer
    bias = Tensor(np.random.randn(4).astype(np.float64), requires_grad=True)
    total += 1; passed += check(
        "linear_layer",
        lambda: ((x @ w) + bias).relu().sum(),
        x, w, bias,
    )

    # Cross-entropy
    logits = t64(4, 3)
    targets = np.array([0, 2, 1, 0])

    def ce():
        lp = logits.log_softmax(axis=-1)
        oh = np.zeros_like(logits.data)
        oh[np.arange(4), targets] = 1.0
        return (lp * Tensor(oh)).sum() * (-0.25)

    total += 1; passed += check("cross_entropy", ce, logits)

    # Multi-step composite (MLP forward)
    w1 = t64(5, 8)
    w2 = t64(8, 3)
    b1 = Tensor(np.random.randn(8).astype(np.float64), requires_grad=True)
    b2 = Tensor(np.random.randn(3).astype(np.float64), requires_grad=True)

    def mlp_forward():
        h = (x @ w1 + b1).relu()
        o = h @ w2 + b2
        return o.log_softmax(axis=-1).sum()

    total += 1; passed += check("mlp_forward", mlp_forward, x, w1, b1, w2, b2)

    print(f"\n  {passed}/{total} tests passed")
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
