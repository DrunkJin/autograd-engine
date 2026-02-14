# autograd-engine

A minimal automatic differentiation engine built from scratch with NumPy. No PyTorch, no TensorFlow — just NumPy and math.

Implements reverse-mode autodiff (backpropagation) with a clean `Tensor` class that tracks computation graphs and computes gradients automatically.

> **Blog Post**: [Autograd Engine from Scratch: 200 Lines to Beat PyTorch](https://tildalice.io/autograd-engine-from-scratch-200-lines/)

## What's Inside

```
nanograd/
├── tensor.py    # Core: Tensor class with 20+ differentiable operations
├── nn.py        # Neural network layers: Linear, ReLU, Sequential, CrossEntropyLoss
└── optim.py     # Optimizers: SGD (with momentum), Adam
```

**Supported operations:** add, sub, mul, div, pow, neg, matmul, sum, mean, max, reshape, transpose, relu, sigmoid, tanh, exp, log, log_softmax — all with correct backward passes including broadcasting.

## Results

### Gradient Correctness — 23/23 tests pass
```
$ python tests/test_gradients.py
  PASS add, sub, mul, div, pow, neg
  PASS broadcast_add, broadcast_mul
  PASS matmul, sum, mean, sum_axis
  PASS relu, sigmoid, tanh, exp, log, log_softmax
  PASS reshape, transpose, linear_layer
  PASS cross_entropy, mlp_forward
  23/23 tests passed
```

### PyTorch Comparison — 10/10 match
```
$ python examples/05_pytorch_comparison.py
  MATCH  x ** 2, relu, sigmoid, tanh, exp, log
  MATCH  matmul, log_softmax, MLP forward, cross_entropy
  10/10 matched (max_diff < 1e-5)
```

### Linear Regression
![Linear Regression](assets/02_linear_regression.png)

### MLP on Moons (99.6% accuracy)
![MLP Moons](assets/03_mlp_moons.png)

### MLP on MNIST (97.2% accuracy)
![MLP MNIST](assets/04_mlp_mnist.png)

## Installation

```bash
pip install numpy matplotlib
# torchvision needed only for MNIST data loading
pip install torchvision
```

## Usage

```python
from nanograd import Tensor

# Automatic differentiation
x = Tensor([3.0], requires_grad=True)
y = (x ** 2 + x).sigmoid()
y.backward()
print(x.grad)  # dy/dx computed automatically

# Train a neural network
from nanograd import nn
from nanograd.optim import Adam

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=1e-3)

# Training loop
logits = model(Tensor(X_batch))
loss = criterion(logits, y_batch)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Run the examples:

```bash
python examples/01_basics.py            # Autograd demo
python examples/02_linear_regression.py  # SGD on synthetic data
python examples/03_mlp_moons.py          # MLP on 2D classification
python examples/04_mlp_mnist.py          # MLP on MNIST (97%+ acc)
python examples/05_pytorch_comparison.py # Gradient comparison vs PyTorch
python tests/test_gradients.py           # 23 gradient correctness tests
```

## How It Works

### 1. Computation Graph
Every operation creates a new `Tensor` that remembers its parents and a `_backward` function:

```python
# c = a + b creates a graph: a ──→ c ←── b
c = a + b  # c._prev = {a, b}, c._backward = ∂c/∂a, ∂c/∂b
```

### 2. Backward Pass
`backward()` topologically sorts the graph and calls each node's `_backward`:

```python
loss.backward()
# 1. Topological sort: find all ancestors of loss
# 2. Reverse order: propagate gradients from loss → inputs
# 3. Each _backward() computes: parent.grad += ∂loss/∂parent
```

### 3. Broadcasting
The trickiest part. When shapes don't match (e.g., `(3,4) + (1,4)`), NumPy broadcasts. The backward pass must **un-broadcast** by summing over the expanded dimensions:

```python
def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)        # remove added dims
    for i, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1 and g > 1:
            grad = grad.sum(axis=i, keepdims=True)  # collapse broadcast dims
    return grad
```

## References

- [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy — inspiration for scalar autograd
- [PyTorch Autograd](https://pytorch.org/docs/stable/autograd.html) — production implementation
- [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767)

## License

MIT
