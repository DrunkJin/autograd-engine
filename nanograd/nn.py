"""
nanograd.nn — Neural network layers built on nanograd.Tensor.

Mirrors PyTorch's nn.Module API: forward(), parameters(), zero_grad().
"""

import numpy as np
from .tensor import Tensor


class Module:
    """Base class for all neural network modules."""

    def __call__(self, *args):
        return self.forward(*args)

    def forward(self, *args):
        raise NotImplementedError

    def parameters(self):
        params = []
        for v in self.__dict__.values():
            if isinstance(v, Tensor) and v.requires_grad:
                params.append(v)
            elif isinstance(v, Module):
                params.extend(v.parameters())
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    """Fully connected layer: y = xW^T + b"""

    def __init__(self, in_features, out_features, bias=True):
        # Kaiming initialization
        scale = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32) * scale,
            requires_grad=True,
        )
        self.bias = (
            Tensor(np.zeros(out_features, dtype=np.float32), requires_grad=True)
            if bias
            else None
        )

    def forward(self, x):
        # x: (batch, in) @ weight.T: (in, out) → (batch, out)
        out = x @ self.weight.transpose()
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            if isinstance(layer, Module):
                params.extend(layer.parameters())
        return params


# ── Loss functions ──────────────────────────────────────────

class MSELoss(Module):
    """Mean Squared Error loss."""

    def forward(self, pred, target):
        diff = pred - target
        return (diff * diff).mean()


class CrossEntropyLoss(Module):
    """Cross-entropy loss from logits (combines log_softmax + NLL)."""

    def forward(self, logits, targets):
        """
        logits: Tensor (batch, num_classes)
        targets: numpy array of class indices (batch,)
        """
        log_probs = logits.log_softmax(axis=-1)
        batch_size = logits.shape[0]
        # Gather log probs at target indices
        targets = np.asarray(targets, dtype=np.int64)
        nll = Tensor(np.zeros(1, dtype=np.float32))
        # Manual gather: pick log_probs[i, targets[i]]
        gathered = log_probs.data[np.arange(batch_size), targets]
        loss_val = -gathered.mean()

        # We need a differentiable path — build it properly
        # One-hot encode targets and use element-wise multiply
        one_hot = np.zeros_like(logits.data)
        one_hot[np.arange(batch_size), targets] = 1.0
        one_hot_t = Tensor(one_hot)

        # loss = -sum(one_hot * log_softmax) / batch_size
        loss = (log_probs * one_hot_t).sum() * (-1.0 / batch_size)
        return loss
