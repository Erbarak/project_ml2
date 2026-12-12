"""A tiny numpy neural-network toolkit (MLP + Adam) used by the VAE and the cGAN.

PyTorch is deliberately not required: every gradient below is derived by hand
and checked against finite differences in ``tests/test_nn.py``.  This keeps the
repository light, deterministic and fully explainable in the viva.
"""
from __future__ import annotations

import numpy as np


def _act(z, kind):
    if kind == "tanh":
        return np.tanh(z)
    if kind == "lrelu":
        return np.where(z > 0, z, 0.2 * z)
    raise ValueError(kind)


def _dact(z, kind):
    if kind == "tanh":
        return 1.0 - np.tanh(z) ** 2
    return np.where(z > 0, 1.0, 0.2)


class MLP:
    """Fully connected net with a linear output layer."""

    def __init__(self, sizes, act="tanh", seed=0):
        rng = np.random.default_rng(seed)
        self.act = act
        self.W = [rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self._cache = []

    def params(self):
        return [p for pair in zip(self.W, self.b) for p in pair]

    def forward(self, x):
        self._cache = []
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            self._cache.append((h, z))
            h = _act(z, self.act) if i < len(self.W) - 1 else z
        return h

    def backward(self, dout):
        """Return (d input, grads aligned with ``params()``)."""
        grads = []
        dh = dout
        for i in reversed(range(len(self.W))):
            h_in, z = self._cache[i]
            dz = dh if i == len(self.W) - 1 else dh * _dact(z, self.act)
            grads = [h_in.T @ dz, dz.sum(0)] + grads
            dh = dz @ self.W[i].T
        return dh, grads


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
