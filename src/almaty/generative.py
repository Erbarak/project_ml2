"""Stage 2 models: a beta-VAE and a conditional GAN, both in numpy."""
from __future__ import annotations

import numpy as np

from .nn import MLP, Adam


class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd

    def inverse(self, Z):
        return Z * self.sd + self.mu


# ------------------------------------------------------------------ beta-VAE

class BetaVAE:
    """Gaussian VAE.  loss = 0.5*||x - x_hat||^2 + beta * KL(q(z|x) || N(0, I))."""

    def __init__(self, d_in=24, d_hidden=64, d_lat=8, beta=1.0, seed=0):
        self.d_lat, self.beta, self.seed = d_lat, beta, seed
        self.enc = MLP([d_in, d_hidden, d_hidden, 2 * d_lat], "tanh", seed)
        self.dec = MLP([d_lat, d_hidden, d_hidden, d_in], "tanh", seed + 1)
        self.rng = np.random.default_rng(seed + 2)

    def encode(self, X):
        o = self.enc.forward(X)
        return o[:, :self.d_lat], np.clip(o[:, self.d_lat:], -10, 4)

    def decode(self, Z):
        return self.dec.forward(Z)

    def loss_and_grads(self, X):
        B = len(X)
        mu, lv = self.encode(X)
        eps = self.rng.normal(size=mu.shape)
        std = np.exp(0.5 * lv)
        z = mu + std * eps
        xr = self.decode(z)
        recon = 0.5 * ((xr - X) ** 2).sum() / B
        kl = -0.5 * (1 + lv - mu ** 2 - np.exp(lv)).sum() / B
        dxr = (xr - X) / B
        dz, g_dec = self.dec.backward(dxr)
        dmu = dz + self.beta * mu / B
        dlv = dz * eps * 0.5 * std + self.beta * 0.5 * (np.exp(lv) - 1) / B
        _, g_enc = self.enc.backward(np.hstack([dmu, dlv]))
        return recon, kl, g_enc + g_dec

    def fit(self, X, epochs=60, batch=256, lr=1e-3):
        opt = Adam(self.enc.params() + self.dec.params(), lr)
        n = len(X)
        hist = []
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            r_tot = k_tot = 0.0
            for i in range(0, n - batch + 1, batch):
                r, k, g = self.loss_and_grads(X[perm[i:i + batch]])
                opt.step(g)
                r_tot += r; k_tot += k
            nb = max(n // batch, 1)
            hist.append((r_tot / nb, k_tot / nb))
        self.history = np.array(hist)
        return self

    def evaluate(self, X):
        """Held-out reconstruction MSE (per value), KL (nats/sample), active dims."""
        mu, lv = self.encode(X)
        xr = self.decode(mu)
        kl = -0.5 * (1 + lv - mu ** 2 - np.exp(lv)).sum(1).mean()
        return {"mse": float(((xr - X) ** 2).mean()), "kl": float(kl),
                "active_dims": int((mu.var(0) > 0.01).sum())}

    def sample(self, n):
        return self.decode(self.rng.normal(size=(n, self.d_lat)))


# ------------------------------------------------------------ conditional GAN

class ConditionalGAN:
    """Vanilla conditional GAN (non-saturating loss, one-sided label smoothing)."""

    def __init__(self, d_data=24, d_cond=9, d_noise=8, d_hidden=64, seed=0):
        self.d_noise, self.d_cond = d_noise, d_cond
        self.G = MLP([d_noise + d_cond, d_hidden, d_hidden, d_data], "lrelu", seed)
        self.D = MLP([d_data + d_cond, d_hidden, d_hidden, 1], "lrelu", seed + 1)
        self.rng = np.random.default_rng(seed + 2)

    def generate(self, C, noise=None):
        if noise is None:
            noise = self.rng.normal(size=(len(C), self.d_noise))
        return self.G.forward(np.hstack([noise, C]))

    @staticmethod
    def _bce_logits(logit, target):
        p = 1.0 / (1.0 + np.exp(-logit))
        loss = -(target * np.log(p + 1e-9) + (1 - target) * np.log(1 - p + 1e-9)).mean()
        return loss, (p - target) / len(logit)

    def fit(self, X, C, steps=6000, batch=128, lr=2e-4, real_label=0.9):
        optD = Adam(self.D.params(), lr, beta1=0.5)
        optG = Adam(self.G.params(), lr, beta1=0.5)
        n = len(X)
        log = []
        for t in range(steps):
            idx = self.rng.integers(0, n, batch)
            xr, c = X[idx], C[idx]
            xf = self.generate(c)
            # --- D step
            lr_, dr = self._bce_logits(self.D.forward(np.hstack([xr, c])), real_label)
            _, gr = self.D.backward(dr.reshape(-1, 1))
            lf, df = self._bce_logits(self.D.forward(np.hstack([xf, c])), 0.0)
            _, gf = self.D.backward(df.reshape(-1, 1))
            optD.step([a + b for a, b in zip(gr, gf)])
            # --- G step (non-saturating: push D(G(z)) -> 1)
            xf = self.generate(c)
            lg, dg = self._bce_logits(self.D.forward(np.hstack([xf, c])), 1.0)
            dx, _ = self.D.backward(dg.reshape(-1, 1))
            _, gG = self.G.backward(dx[:, :xf.shape[1]])
            optG.step(gG)
            if t % 200 == 0:
                log.append((t, lr_ + lf, lg))
        self.log = np.array(log)
        return self
