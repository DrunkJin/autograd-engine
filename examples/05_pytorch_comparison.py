"""Side-by-side comparison: nanograd vs PyTorch gradients.

Proves nanograd computes identical gradients to PyTorch.
"""

import sys
import numpy as np

sys.path.insert(0, ".")
from nanograd import Tensor as nTensor

import torch


def compare(name, x_np, fn_nano, fn_torch):
    """Compare gradients between nanograd and PyTorch."""
    # nanograd
    x_n = nTensor(x_np.copy().astype(np.float32), requires_grad=True)
    out_n = fn_nano(x_n)
    out_n.backward()

    # PyTorch
    x_t = torch.tensor(x_np.copy().astype(np.float32), requires_grad=True)
    out_t = fn_torch(x_t)
    out_t.backward()

    nano_grad = x_n.grad
    torch_grad = x_t.grad.numpy()
    max_diff = np.max(np.abs(nano_grad - torch_grad))
    match = max_diff < 1e-5
    status = "MATCH" if match else "DIFF"

    print(f"  {status}  {name:<30s}  max_diff={max_diff:.2e}")
    if not match:
        print(f"         nanograd: {nano_grad.ravel()[:5]}")
        print(f"         pytorch:  {torch_grad.ravel()[:5]}")
    return match


def main():
    np.random.seed(42)
    print("=" * 55)
    print("  nanograd vs PyTorch — Gradient Comparison")
    print("=" * 55)

    x = np.random.randn(4, 5).astype(np.float32)
    w = np.random.randn(5, 3).astype(np.float32)

    results = []

    # Basic ops
    results.append(compare("x ** 2", x,
        lambda t: (t ** 2).sum(),
        lambda t: (t ** 2).sum()))

    results.append(compare("relu(x)", x,
        lambda t: t.relu().sum(),
        lambda t: torch.relu(t).sum()))

    results.append(compare("sigmoid(x)", x,
        lambda t: t.sigmoid().sum(),
        lambda t: torch.sigmoid(t).sum()))

    results.append(compare("tanh(x)", x,
        lambda t: t.tanh().sum(),
        lambda t: torch.tanh(t).sum()))

    results.append(compare("exp(0.5*x)", x,
        lambda t: (t * 0.5).exp().sum(),
        lambda t: (t * 0.5).exp().sum()))

    results.append(compare("log(x²+1)", x,
        lambda t: (t * t + 1).log().sum(),
        lambda t: (t * t + 1).log().sum()))

    # Matmul
    results.append(compare("x @ W", x,
        lambda t: (t @ nTensor(w)).sum(),
        lambda t: (t @ torch.tensor(w)).sum()))

    # log_softmax
    results.append(compare("log_softmax(x)", x,
        lambda t: t.log_softmax(axis=-1).sum(),
        lambda t: torch.log_softmax(t, dim=-1).sum()))

    # MLP forward
    w1 = np.random.randn(5, 8).astype(np.float32) * 0.1
    w2 = np.random.randn(8, 3).astype(np.float32) * 0.1

    results.append(compare("MLP: relu(x@W1)@W2", x,
        lambda t: ((t @ nTensor(w1)).relu() @ nTensor(w2)).sum(),
        lambda t: (torch.relu(t @ torch.tensor(w1)) @ torch.tensor(w2)).sum()))

    # Cross-entropy
    targets = np.array([0, 2, 1, 0])
    results.append(compare("cross_entropy", x[:, :3],
        lambda t: _nano_ce(t, targets),
        lambda t: torch.nn.functional.cross_entropy(t, torch.tensor(targets))))

    print(f"\n  {sum(results)}/{len(results)} matched")
    print("=" * 55)


def _nano_ce(logits, targets):
    lp = logits.log_softmax(axis=-1)
    oh = np.zeros_like(logits.data)
    oh[np.arange(len(targets)), targets] = 1.0
    return (lp * nTensor(oh)).sum() * (-1.0 / len(targets))


if __name__ == "__main__":
    main()
