import copy

import numpy as np

from almaty.generative import BetaVAE
from almaty.nn import MLP


def _numeric_grad(loss, p, grad, tol):
    worst = 0.0
    it = np.nditer(p, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = p[i]
        p[i] = old + 1e-6; a = loss()
        p[i] = old - 1e-6; b = loss()
        p[i] = old
        worst = max(worst, abs((a - b) / 2e-6 - grad[i]))
    assert worst < tol


def test_mlp_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    m = MLP([4, 6, 5, 2], "lrelu", 1)
    x, t = rng.normal(size=(3, 4)), rng.normal(size=(3, 2))
    out = m.forward(x)
    _, grads = m.backward(out - t)
    for p, g in zip(m.params(), grads):
        _numeric_grad(lambda: 0.5 * ((m.forward(x) - t) ** 2).sum(), p, g, 1e-5)


def test_vae_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    v = BetaVAE(5, 6, 3, beta=0.7, seed=2)
    X = rng.normal(size=(4, 5))
    state = copy.deepcopy(v.rng.bit_generator.state)

    def loss():
        v.rng.bit_generator.state = copy.deepcopy(state)
        r, k, _ = v.loss_and_grads(X)
        return r + v.beta * k

    v.rng.bit_generator.state = copy.deepcopy(state)
    _, _, grads = v.loss_and_grads(X)
    for p, g in zip(v.enc.params() + v.dec.params(), grads):
        _numeric_grad(loss, p, g, 1e-5)


def test_vae_training_reduces_loss():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(512, 6)) @ rng.normal(size=(6, 6))
    v = BetaVAE(6, 16, 3, beta=0.1, seed=0).fit(X, epochs=15, batch=64)
    assert v.history[-1].sum() < v.history[0].sum()
