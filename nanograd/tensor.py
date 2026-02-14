"""
nanograd.tensor — A minimal autograd engine built on NumPy.

Implements reverse-mode automatic differentiation. Each Tensor tracks
its computation graph and can compute gradients via backpropagation.
"""

import numpy as np


def _unbroadcast(grad, shape):
    """Sum out axes that were broadcast during the forward pass."""
    # 1) Remove leading dims that were added by broadcasting
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2) Sum over dims that were broadcast (size 1 → size n)
    for i, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1 and g > 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    """A NumPy-backed tensor with automatic differentiation."""

    def __init__(self, data, _children=(), _op="", requires_grad=False):
        if isinstance(data, np.ndarray):
            self.data = data
        elif isinstance(data, (np.floating, np.integer)):
            self.data = np.asarray(data)
        else:
            self.data = np.asarray(data, dtype=np.float32)
        self.grad = None
        self.requires_grad = requires_grad
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        return self.transpose()

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    # ── Helpers ──────────────────────────────────────────────

    def _needs_grad(self, *others):
        return self.requires_grad or any(
            getattr(o, "requires_grad", False) for o in others
        )

    def _ensure_tensor(self, other):
        if isinstance(other, Tensor):
            return other
        return Tensor(other)

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data.copy())

    # ── Core backward ───────────────────────────────────────

    def backward(self, grad=None):
        if grad is None:
            assert self.data.size == 1, "backward() requires scalar output"
            grad = np.ones_like(self.data)

        self.grad = grad if self.grad is None else self.grad + grad

        # Topological sort
        topo = []
        visited = set()

        def _build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev:
                    _build(child)
                topo.append(v)

        _build(self)

        for node in reversed(topo):
            node._backward()

    # ── Arithmetic ops ──────────────────────────────────────

    def __add__(self, other):
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data + other.data,
            (self, other),
            "+",
            self._needs_grad(other),
        )

        def _backward():
            if self.requires_grad:
                g = _unbroadcast(out.grad, self.shape)
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = _unbroadcast(out.grad, other.shape)
                other.grad = g if other.grad is None else other.grad + g

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        out = Tensor(-self.data, (self,), "neg", self.requires_grad)

        def _backward():
            if self.requires_grad:
                g = -out.grad
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-self._ensure_tensor(other))

    def __rsub__(self, other):
        return self._ensure_tensor(other) + (-self)

    def __mul__(self, other):
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data * other.data,
            (self, other),
            "*",
            self._needs_grad(other),
        )

        def _backward():
            if self.requires_grad:
                g = _unbroadcast(out.grad * other.data, self.shape)
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = _unbroadcast(out.grad * self.data, other.shape)
                other.grad = g if other.grad is None else other.grad + g

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data / other.data,
            (self, other),
            "/",
            self._needs_grad(other),
        )

        def _backward():
            if self.requires_grad:
                g = _unbroadcast(out.grad / other.data, self.shape)
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = _unbroadcast(
                    -out.grad * self.data / (other.data ** 2), other.shape
                )
                other.grad = g if other.grad is None else other.grad + g

        out._backward = _backward
        return out

    def __rtruediv__(self, other):
        return self._ensure_tensor(other) / self

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "only scalar powers supported"
        out = Tensor(self.data ** n, (self,), f"**{n}", self.requires_grad)

        def _backward():
            if self.requires_grad:
                g = out.grad * n * self.data ** (n - 1)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    # ── Matrix ops ──────────────────────────────────────────

    def matmul(self, other):
        other = self._ensure_tensor(other)
        out = Tensor(
            self.data @ other.data,
            (self, other),
            "@",
            self._needs_grad(other),
        )

        def _backward():
            if self.requires_grad:
                # For 2D: dself = dout @ other^T
                # For batched: same logic, np.matmul handles it
                g = out.grad @ np.swapaxes(other.data, -2, -1)
                g = _unbroadcast(g, self.shape)
                self.grad = g if self.grad is None else self.grad + g
            if other.requires_grad:
                g = np.swapaxes(self.data, -2, -1) @ out.grad
                g = _unbroadcast(g, other.shape)
                other.grad = g if other.grad is None else other.grad + g

        out._backward = _backward
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    # ── Reduction ops ───────────────────────────────────────

    def sum(self, axis=None, keepdims=False):
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            (self,),
            "sum",
            self.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                g = out.grad
                # Expand dims that were reduced
                if axis is not None and not keepdims:
                    if isinstance(axis, int):
                        g = np.expand_dims(g, axis)
                    else:
                        for ax in sorted(axis):
                            g = np.expand_dims(g, ax)
                g = np.broadcast_to(g, self.shape).copy()
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.data.size
        elif isinstance(axis, int):
            n = self.data.shape[axis]
        else:
            n = np.prod([self.data.shape[a] for a in axis])
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis=None, keepdims=False):
        out_data = self.data.max(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, (self,), "max", self.requires_grad)

        def _backward():
            if self.requires_grad:
                # Gradient flows only to the max elements
                max_expanded = out_data
                if axis is not None and not keepdims:
                    max_expanded = np.expand_dims(max_expanded, axis)
                mask = (self.data == max_expanded).astype(np.float32)
                # Normalize if multiple maxima
                count = mask.sum(axis=axis, keepdims=True)
                mask = mask / count
                g = out.grad
                if axis is not None and not keepdims:
                    g = np.expand_dims(g, axis)
                g = np.broadcast_to(g, self.shape) * mask
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    # ── Shape ops ───────────────────────────────────────────

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor(
            self.data.reshape(shape), (self,), "reshape", self.requires_grad
        )

        def _backward():
            if self.requires_grad:
                g = out.grad.reshape(self.shape)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def transpose(self, *axes):
        axes = axes if axes else None
        out = Tensor(
            self.data.transpose(axes), (self,), "T", self.requires_grad
        )

        def _backward():
            if self.requires_grad:
                if axes is None:
                    g = out.grad.transpose()
                else:
                    # Inverse permutation
                    inv = [0] * len(axes)
                    for i, a in enumerate(axes):
                        inv[a] = i
                    g = out.grad.transpose(inv)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    # ── Activation functions ────────────────────────────────

    def relu(self):
        out = Tensor(
            np.maximum(0, self.data), (self,), "relu", self.requires_grad
        )

        def _backward():
            if self.requires_grad:
                g = out.grad * (self.data > 0).astype(np.float32)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        out = Tensor(s, (self,), "sigmoid", self.requires_grad)

        def _backward():
            if self.requires_grad:
                g = out.grad * s * (1 - s)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh", self.requires_grad)

        def _backward():
            if self.requires_grad:
                g = out.grad * (1 - t ** 2)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(np.clip(self.data, -500, 500))
        out = Tensor(e, (self,), "exp", self.requires_grad)

        def _backward():
            if self.requires_grad:
                g = out.grad * e
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(
            np.log(np.clip(self.data, 1e-12, None)),
            (self,),
            "log",
            self.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                g = out.grad / np.clip(self.data, 1e-12, None)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    def log_softmax(self, axis=-1):
        """Numerically stable log-softmax."""
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        log_sum_exp = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        out_data = shifted - log_sum_exp
        out = Tensor(out_data, (self,), "log_softmax", self.requires_grad)

        def _backward():
            if self.requires_grad:
                softmax = np.exp(out_data)
                g = out.grad - softmax * out.grad.sum(axis=axis, keepdims=True)
                self.grad = g if self.grad is None else self.grad + g

        out._backward = _backward
        return out

    # ── Convenience ─────────────────────────────────────────

    def numpy(self):
        return self.data.copy()

    def item(self):
        return self.data.item()

    @staticmethod
    def randn(*shape, requires_grad=False):
        return Tensor(
            np.random.randn(*shape).astype(np.float32),
            requires_grad=requires_grad,
        )

    @staticmethod
    def zeros(*shape, requires_grad=False):
        return Tensor(np.zeros(shape, dtype=np.float32), requires_grad=requires_grad)

    @staticmethod
    def ones(*shape, requires_grad=False):
        return Tensor(np.ones(shape, dtype=np.float32), requires_grad=requires_grad)
