"""
nnue_infer.py - CPU inference for the NNUE value network, with incremental accumulator updates.

The first layer is a sum of weight rows over the active binary features. A candidate placement
changes only a few features relative to its parent position, so
    acc(child) = acc(parent) + sum(W[added]) - sum(W[removed])
instead of summing all ~50 active rows again. The small layers after it run batched over all
candidates. Weights are plain numpy float32 (exported from the torch model); there is no torch
dependency at inference time and no quantization yet.
"""
from typing import Tuple

import numpy as np


class NNUEInfer:
    def __init__(self, ft_w, ft_b, w1, b1, w2, b2, wo, bo):
        f = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        self.ft_w, self.ft_b = f(ft_w), f(ft_b)
        self.w1, self.b1, self.w2, self.b2, self.wo, self.bo = map(f, (w1, b1, w2, b2, wo, bo))
        self.width = self.ft_w.shape[1]
        self.meta = {}   # training metadata (shaping settings, gamma), set when loaded from a checkpoint

    # ---- conversion / io
    @classmethod
    def from_torch(cls, net) -> "NNUEInfer":
        g = lambda t: t.detach().cpu().numpy()
        inf = cls(g(net.ft.weight), g(net.ft_bias), g(net.l1.weight), g(net.l1.bias),
                  g(net.l2.weight), g(net.l2.bias), g(net.out.weight), g(net.out.bias))
        inf.meta = dict(getattr(net, "meta", None) or {})
        return inf

    @classmethod
    def random(cls, n_feat: int, width=128, h1=32, h2=32, n_buckets=8, seed=0) -> "NNUEInfer":
        r = np.random.default_rng(seed)
        n = lambda *s: r.standard_normal(s) * 0.1
        return cls(n(n_feat, width), n(width), n(h1, width), n(h1), n(h2, h1), n(h2),
                   n(n_buckets, h2), n(n_buckets))

    def save(self, path: str):
        np.savez(path, ft_w=self.ft_w, ft_b=self.ft_b, w1=self.w1, b1=self.b1, w2=self.w2,
                 b2=self.b2, wo=self.wo, bo=self.bo)

    @classmethod
    def load(cls, path: str) -> "NNUEInfer":
        d = np.load(path)
        return cls(*(d[k] for k in ("ft_w", "ft_b", "w1", "b1", "w2", "b2", "wo", "bo")))

    # ---- accumulator
    def full(self, idx: np.ndarray) -> np.ndarray:
        return self.ft_b + self.ft_w[idx].sum(axis=0)

    def update(self, acc: np.ndarray, parent_idx: np.ndarray, child_idx: np.ndarray
               ) -> Tuple[np.ndarray, int]:
        """Child accumulator from the parent's. Index arrays must be sorted and unique.
        Returns (accumulator, number of features added + removed)."""
        add = np.setdiff1d(child_idx, parent_idx, assume_unique=True)
        rem = np.setdiff1d(parent_idx, child_idx, assume_unique=True)
        out = acc
        if len(add):
            out = out + self.ft_w[add].sum(axis=0)
        if len(rem):
            out = out - self.ft_w[rem].sum(axis=0)
        return out, len(add) + len(rem)

    # ---- the small layers (batched)
    def head(self, accs: np.ndarray, buckets: np.ndarray) -> np.ndarray:
        x = np.clip(accs, 0.0, 1.0)
        x = np.clip(x @ self.w1.T + self.b1, 0.0, 1.0)
        x = np.clip(x @ self.w2.T + self.b2, 0.0, 1.0)
        out = x @ self.wo.T + self.bo
        return out[np.arange(len(out)), buckets]